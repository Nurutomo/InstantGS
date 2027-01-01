import os
import numpy as np
from utils.system_utils import replace_file


PLY_TYPES = {"char": "|i1", "uchar": "|u1", "short": "<i2", "ushort": "<u2",
             "int": "<i4", "uint": "<u4", "float": "<f4", "double": "<f8"}
VERTEX_ELEMENT = "vertex"


def write_ply(path, elements, *, create_only=False):
    names = {dtype: name for name, dtype in PLY_TYPES.items()}
    lines = ["ply", "format binary_little_endian 1.0"]
    packed = []
    for name, data in elements:
        fields = data.dtype.names
        types = [data.dtype.fields[field][0].str for field in fields]
        lines.append(f"element {name} {len(data)}")
        lines += [f"property {names[t]} {field}" for field, t in zip(fields, types)]
        packed.append(np.ascontiguousarray(data, list(zip(fields, types))))
    lines.append("end_header")
    header = ("\n".join(lines) + "\n").encode("ascii")
    replace_file(path, [header, *packed], create_only=create_only)


def read_ply(path):
    def refuse(what, expected, line):
        raise ValueError(f"{path}: {what} must be {expected}, got {line[:80]!r}")

    types = {**PLY_TYPES, **{np.dtype(dtype).name: dtype for dtype in PLY_TYPES.values()}}
    max_header_line = 4096
    elements = []
    with open(path, "rb") as file:
        for what, expected in (("first line", b"ply\n"), ("format line", b"format binary_little_endian 1.0\n")):
            line = file.readline(max_header_line)
            if line != expected:
                refuse(what, expected, line)
        while True:
            line = file.readline(max_header_line)
            words = line.decode("ascii", "replace").split()
            if words == ["end_header"]:
                break
            if words[:1] in (["comment"], ["obj_info"]):
                continue
            if len(words) == 3 and words[0] == "element" and words[2].isdigit():
                elements.append((words[1], int(words[2]), []))
            elif len(words) == 3 and words[0] == "property" and words[1] in types and elements:
                elements[-1][2].append((words[2], types[words[1]]))
            else:
                refuse("header line", "an element or a scalar property", line)
        offset, size = file.tell(), os.fstat(file.fileno()).st_size
        out = {}
        for name, count, properties in elements:
            dtype = np.dtype(properties)
            if count * dtype.itemsize > size - offset:
                raise ValueError(f"{path}: file is truncated")
            out[name] = np.memmap(file, dtype, "c", offset, (count,)) if count else np.empty(0, dtype)
            offset += count * dtype.itemsize
    return out
