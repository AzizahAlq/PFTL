from fixed_protocol import CLASSES, GLOBAL_IDS
GLOBAL_LABEL_MAP={c:i for i,c in enumerate(CLASSES)}
EXPECTED_CLASS_IDS_BY_CLIENT={c:set(ids) for c,ids in GLOBAL_IDS.items()}
