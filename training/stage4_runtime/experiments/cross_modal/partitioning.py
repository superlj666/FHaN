import json, hashlib

def split_hash(split, valid):
    return hashlib.sha256(json.dumps({"train": split, "validation": valid},
                                     separators=(",", ":")).encode()).hexdigest()
