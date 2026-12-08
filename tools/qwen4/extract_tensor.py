#!/usr/bin/env python3
# Extract one tensor's raw bytes from a safetensors file (stdlib only). PR-5f lm_head A/B helper.
import json, struct, sys, os

def main():
    st_path, tensor, out = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(st_path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
        info = header[tensor]
        beg, end = info['data_offsets']
        f.seek(8 + n + beg)
        data = f.read(end - beg)
    meta = {'dtype': info['dtype'], 'shape': info['shape'], 'bytes': len(data)}
    with open(out + '.json', 'w') as fp:
        json.dump(meta, fp)
    tmp = out + '.part'
    with open(tmp, 'wb') as fp:
        fp.write(data)
    os.replace(tmp, out)
    print(meta)

main()
