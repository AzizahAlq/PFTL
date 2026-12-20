"""Synthetic smoke test: no dataset or training dependencies beyond numpy/pandas/sklearn."""
import tempfile,os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
with tempfile.TemporaryDirectory() as tmp:
    os.environ["DATASET_DIR"]=str(Path(tmp)/"datasets")
    os.environ["SPLIT_DIR"]=str(Path(tmp)/"splits")
    import fixed_protocol as f
    import numpy as np,pandas as pd
    from sklearn.preprocessing import LabelEncoder
    f.DATA.mkdir()
    mapping=json.loads(f.MAPPING.read_text())
    for i in range(1,7):
        c=f"client{i}"
        entries=mapping[c]["local_to_global"]
        y=np.repeat(np.arange(len(entries)),50)
        df=pd.DataFrame({"signal":np.arange(len(y),dtype=float),"local_label_id":y,"semantic_label":[entries[str(k)]["semantic_label"] for k in y],"attack_cat":["x"]*len(y),"global_label_id":[entries[str(k)]["global_id"] for k in y]})
        invalid=df.copy(); invalid.loc[0,"global_label_id"]=-1
        invalid.to_csv(f.dataset_path(c),index=False)
        try:f.load_raw(c,f.dataset_path(c))
        except ValueError:pass
        else:raise AssertionError("Incorrect global-label ID accepted")
        df.to_csv(f.dataset_path(c),index=False)
        f.prepare(c);f.prepare(c)
        d=f.read_frame(c,f.dataset_path(c),Path(tmp)/c)
        assert list(f.features(d))==["signal"]
        labels=f.encode(LabelEncoder(),d,c)
        rows=np.arange(len(y))
        tv,te=f.partition(c,"test",rows,stratify=labels)
        tr,va=f.partition(c,"validation",tv,stratify=labels[tv])
        meta,parts=f.verify(c,f.dataset_path(c),d,y,list(mapping[c]["local_to_global"][str(k)]["semantic_label"] for k in range(len(entries))))
        assert np.array_equal(tr,parts[0]) and np.array_equal(va,parts[1]) and np.array_equal(te,parts[2])
        with open(f.dataset_path(c),"a") as stream:stream.write("\n")
        try:f.read_frame(c,f.dataset_path(c),Path(tmp)/c)
        except ValueError:pass
        else:raise AssertionError("Data modification accepted")
    # Test full multi-array selection and validation for original Client 3 front end.
    print("PASS: all six clients, split identity, feature exclusion, immutable dataset check.")
