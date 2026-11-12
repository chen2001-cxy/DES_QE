"""Minimal PDF text extractor (no third-party libs).

Handles classic PDFs with FlateDecode content streams, Type0/TrueType fonts
and ToUnicode CMaps. Intended only for reading local reference PDFs.
"""
import re
import sys
import zlib


def load_objects(data):
    objs = {}
    for m in re.finditer(rb"(?m)^\s*(\d+)\s+(\d+)\s+obj\b", data):
        num = int(m.group(1))
        start = m.end()
        end = data.find(b"endobj", start)
        if end < 0:
            continue
        body = data[start:end]
        sm = re.search(rb"stream\r?\n", body)
        stream = None
        if sm:
            raw = body[sm.end():]
            em = raw.rfind(b"endstream")
            if em >= 0:
                raw = raw[:em]
            raw = raw.rstrip(b"\r\n")
            length = None
            lm = re.search(rb"/Length\s+(\d+)", body[: sm.start()])
            if lm:
                length = int(lm.group(1))
            if length is not None and length <= len(raw) + 2:
                raw = raw[:length]
            stream = raw
            body = body[: sm.start()]
        objs[num] = {"dict": body, "stream": stream}
    return objs


def get_ref(d, key):
    m = re.search((r"/" + key + r"\s+(\d+)\s+\d+\s+R").encode(), d)
    return int(m.group(1)) if m else None


def get_int(d, key):
    m = re.search((r"/" + key + r"\s+(\d+)").encode(), d)
    return int(m.group(1)) if m else None


def get_name(d, key):
    m = re.search((r"/" + key + r"\s*/([A-Za-z0-9#_.+-]+)").encode(), d)
    return m.group(1).decode("latin-1") if m else None


def decode_stream(obj):
    s = obj["stream"]
    if s is None:
        return b""
    if b"/FlateDecode" in obj["dict"]:
        try:
            return zlib.decompress(s)
        except zlib.error:
            # tolerate trailing garbage
            try:
                return zlib.decompressobj().decompress(s)
            except zlib.error:
                return b""
    return s


def parse_tounicode(cmap_bytes):
    mapping = {}
    txt = cmap_bytes
    for m in re.finditer(rb"beginbfchar(.*?)endbfchar", txt, re.S):
        for pair in re.finditer(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", m.group(1)):
            src = int(pair.group(1), 16)
            dst = pair.group(2).decode()
            mapping[src] = "".join(
                chr(int(dst[i : i + 4], 16)) for i in range(0, len(dst), 4)
            )
    for m in re.finditer(rb"beginbfrange(.*?)endbfrange", txt, re.S):
        body = m.group(1)
        for r in re.finditer(
            rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[(.*?)\])",
            body,
            re.S,
        ):
            lo, hi = int(r.group(1), 16), int(r.group(2), 16)
            if r.group(3):
                base = r.group(3).decode()
                base_val = int(base, 16)
                for i, code in enumerate(range(lo, hi + 1)):
                    mapping[code] = chr(base_val + i)
            else:
                items = re.findall(rb"<([0-9A-Fa-f]+)>", r.group(4))
                for i, code in enumerate(range(lo, hi + 1)):
                    if i < len(items):
                        h = items[i].decode()
                        mapping[code] = "".join(
                            chr(int(h[j : j + 4], 16)) for j in range(0, len(h), 4)
                        )
    return mapping


def page_objects(objs):
    root = None
    for num, o in objs.items():
        d = o["dict"]
        if b"/Type" in d and b"/Catalog" in d:
            root = num
            break
    pages = []
    if root is not None:
        pages_ref = get_ref(objs[root]["dict"], "Pages")
        stack = [pages_ref]
        seen = set()
        while stack:
            ref = stack.pop()
            if ref is None or ref in seen or ref not in objs:
                continue
            seen.add(ref)
            d = objs[ref]["dict"]
            if re.search(rb"/Type\s*/Pages", d):
                kids = []
                km = re.search(rb"/Kids\s*\[(.*?)\]", d, re.S)
                if km:
                    kids = [int(x) for x in re.findall(rb"(\d+)\s+\d+\s+R", km.group(1))]
                stack.extend(reversed(kids))
            elif re.search(rb"/Type\s*/Page\b", d):
                pages.append(ref)
    if not pages:
        pages = [
            n
            for n, o in sorted(objs.items())
            if re.search(rb"/Type\s*/Page\b", o["dict"])
        ]
    return pages


def font_map(objs, page_dict):
    fonts = {}
    res_ref = get_ref(page_dict, "Resources")
    res = objs[res_ref]["dict"] if res_ref in objs else page_dict
    fm = re.search(rb"/Font\s*<<(.*?)>>", res, re.S)
    if not fm:
        fref = get_ref(res, "Font")
        if fref in objs:
            fm = re.search(rb"<<(.*?)>>", objs[fref]["dict"], re.S)
    if not fm:
        return fonts
    for m in re.finditer(rb"/([A-Za-z0-9#_.+-]+)\s+(\d+)\s+\d+\s+R", fm.group(1)):
        name = m.group(1).decode("latin-1")
        fnum = int(m.group(2))
        fdict = objs.get(fnum, {}).get("dict", b"")
        tu = get_ref(fdict, "ToUnicode")
        cmap = {}
        if tu in objs:
            cmap = parse_tounicode(decode_stream(objs[tu]))
        two_byte = b"/Type0" in fdict or b"Identity-H" in fdict
        fonts[name] = (cmap, two_byte)
    return fonts


def unescape_pdf_string(s):
    out = bytearray()
    i = 0
    while i < len(s):
        c = s[i]
        if c == 0x5C and i + 1 < len(s):
            n = s[i + 1]
            mp = {0x6E: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12}
            if n in mp:
                out.append(mp[n])
                i += 2
            elif 0x30 <= n <= 0x37:
                j = i + 1
                oct_digits = b""
                while j < len(s) and len(oct_digits) < 3 and 0x30 <= s[j] <= 0x37:
                    oct_digits += bytes([s[j]])
                    j += 1
                out.append(int(oct_digits, 8) & 0xFF)
                i = j
            else:
                out.append(n)
                i += 2
        else:
            out.append(c)
            i += 1
    return bytes(out)


def decode_text(raw, font):
    cmap, two_byte = font
    if two_byte:
        codes = [int.from_bytes(raw[i : i + 2], "big") for i in range(0, len(raw) - 1, 2)]
    else:
        codes = list(raw)
    if cmap:
        return "".join(cmap.get(c, "") for c in codes)
    try:
        return raw.decode("latin-1")
    except Exception:
        return ""


TOKEN_RE = re.compile(
    rb"\s*(?:(%[^\n]*)|(\()|(<<|>>|\[|\])|(<[0-9A-Fa-f\s]*>)|(/[^\s/<>\[\]()]+)|([+-]?\d*\.?\d+)|([A-Za-z'\"*]+))",
    re.S,
)


def extract_page(objs, page_num):
    page_dict = objs[page_num]["dict"]
    fonts = font_map(objs, page_dict)
    contents = []
    cm = re.search(rb"/Contents\s*(\[.*?\]|\d+\s+\d+\s+R)", page_dict, re.S)
    if cm:
        refs = [int(x) for x in re.findall(rb"(\d+)\s+\d+\s+R", cm.group(1))]
        for r in refs:
            if r in objs:
                contents.append(decode_stream(objs[r]))
    data = b"\n".join(contents)
    out = []
    cur_font = ("", False)
    cur_cmap = ({}, False)
    stack = []  # operand stack
    i = 0
    line = []
    while i < len(data):
        m = TOKEN_RE.match(data, i)
        if not m:
            i += 1
            continue
        i = m.end()
        comment, lpar, bracket, hexstr, name, number, op = m.groups()
        if lpar:
            # parse literal string with balanced parens
            depth = 1
            j = m.end()
            start = j
            buf = bytearray()
            while j < len(data) and depth > 0:
                c = data[j]
                if c == 0x5C:
                    buf += data[j : j + 2]
                    j += 2
                    continue
                if c == 0x28:
                    depth += 1
                    if depth > 1:
                        buf.append(c)
                elif c == 0x29:
                    depth -= 1
                    if depth > 0:
                        buf.append(c)
                else:
                    buf.append(c)
                j += 1
            stack.append(("str", unescape_pdf_string(bytes(buf))))
            i = j
            continue
        if hexstr:
            h = re.sub(rb"[^0-9A-Fa-f]", b"", hexstr)
            if len(h) % 2:
                h += b"0"
            stack.append(("str", bytes.fromhex(h.decode())))
            continue
        if bracket in (b"[", b"]"):
            stack.append(("arr" if bracket == b"[" else "endarr", None))
            continue
        if name:
            stack.append(("name", name[1:].decode("latin-1")))
            continue
        if number is not None:
            try:
                stack.append(("num", float(number)))
            except ValueError:
                pass
            continue
        if op:
            token = op.decode("latin-1")
            if token == "Tf":
                # find last name before last two nums
                for k in range(len(stack) - 1, -1, -1):
                    if stack[k][0] == "name":
                        nm = stack[k][1]
                        cur_font = fonts.get(nm, ({}, False))
                        break
            elif token in ("Tj", "'", '"'):
                for k in range(len(stack) - 1, -1, -1):
                    if stack[k][0] == "str":
                        line.append(decode_text(stack[k][1], cur_font))
                        break
                if token in ("'", '"'):
                    out.append("".join(line))
                    line = []
            elif token == "TJ":
                arr = []
                for k in range(len(stack) - 1, -1, -1):
                    if stack[k][0] == "arr":
                        arr = stack[k + 1 :]
                        break
                for kind, val in arr:
                    if kind == "str":
                        line.append(decode_text(val, cur_font))
                    elif kind == "num" and val < -120:
                        line.append(" ")
            elif token in ("Td", "TD", "T*", "ET"):
                if line:
                    out.append("".join(line))
                    line = []
            elif token == "BT":
                if line:
                    out.append("".join(line))
                    line = []
            stack = []
        elif comment:
            pass
    if line:
        out.append("".join(line))
    return "\n".join(x for x in out if x.strip())


def main(path):
    data = open(path, "rb").read()
    objs = load_objects(data)
    pages = page_objects(objs)
    print(f"# {path}\n# pages={len(pages)}", file=sys.stderr)
    for idx, p in enumerate(pages, 1):
        print(f"\n===== PAGE {idx} =====")
        try:
            print(extract_page(objs, p))
        except Exception as e:
            print(f"[extract error: {e}]", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
