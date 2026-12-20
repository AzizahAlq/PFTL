"""Exercise restored AlignFed data loaders and FedGH split preparation without TF/gRPC training.
The stub implements TensorFlow's constant operation only; it is not a model runtime.
"""
import os,sys,json,tempfile,importlib.util,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
EXP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP))
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    os.environ["DATASET_DIR"]=str(tmp/"data")
    os.environ["SPLIT_DIR"]=str(tmp/"splits")
    import fixed_protocol as fp
    fp.DATA.mkdir()
    mapping=json.loads(fp.MAPPING.read_text())
    gh_path=EXP/"FedGH_Exp1/FedGH/client_common.py"
    spec=importlib.util.spec_from_file_location("fedgh_data",gh_path)
    gh=importlib.util.module_from_spec(spec);spec.loader.exec_module(gh)
    # Only load data functions; grpc is not invoked.
    sys.modules.setdefault("grpc",types.ModuleType("grpc"))
    tf=SimpleNamespace(constant=lambda x,dtype=None:np.asarray(x,dtype=dtype),float32=np.float32)
    for i in range(1,7):
        cid=f"client{i}"; entries=mapping[cid]["local_to_global"]
        y=np.repeat(np.arange(len(entries)),50)
        columns={f"feature_{j}":np.arange(len(y),dtype=float)+j for j in range(40)}
        df=pd.DataFrame({**columns,"local_label_id":y,"semantic_label":[entries[str(k)]["semantic_label"] for k in y],"Label":y,"global_label_id":[entries[str(k)]["global_id"] for k in y]})
        df.to_csv(fp.dataset_path(cid),index=False)
        fp.prepare(cid)
        source=EXP/"AlignFed_Exp1/AlignFed"/f"client{i}.py"
        spec=importlib.util.spec_from_file_location(f"align_client{i}",source)
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        cls=getattr(m,f"Client{i}")
        obj=cls.__new__(cls)
        obj.tf=tf;obj.args=SimpleNamespace(label_column="local_label_id",test_fraction=.15,val_fraction=.15,num_global_classes=61,fedproto_manifest=None,batch_size=256,lr=.001,embedding_dim=8,output_dir=str(tmp),seed=123,rounds=20,local_epochs=1,alignment_weight=1.0,temperature=.1)
        obj.client_id=cid;obj.seed=123;obj.dataset_dir=fp.DATA;obj.output_dir=tmp/cid;obj.output_dir.mkdir()
        obj.local_to_global={int(k):int(v["global_id"]) for k,v in entries.items()}
        obj.local_to_semantic={int(k):v["semantic_label"] for k,v in entries.items()}
        obj.allowed=sorted(obj.local_to_global.values());obj.num_classes=len(obj.allowed)
        obj.batch_size=256
        if i<=3:obj._load_data()
        else:obj._load_data(fp.DATA)
        d,labels,classes=fp.load_raw(cid,fp.dataset_path(cid));meta,(tr,va,te,co)=fp.verify(cid,fp.dataset_path(cid),d,labels,classes)
        glob=np.asarray([obj.local_to_global[k] for k in y])
        for name,idx in [("train",tr),("val",va),("test",te)]:
            X,lab=obj.splits[name]
            assert np.array_equal(lab,glob[idx]),(cid,name)
            assert X.shape==(len(idx),40,1),(cid,name,X.shape)
        assert np.array_equal(obj.common_test_positions,co),cid
        assert json.loads((obj.output_dir/"fixed_split_metadata.json").read_text())==meta
        args=SimpleNamespace(output_dir=str(tmp/"fedgh"),seed=123,num_global_classes=61)
        out,gh_splits,gh_test,gh_common,cw,feature_count=gh.load_client_data(i,fp.dataset_path(cid),mapping[cid],args)
        assert feature_count==40 and np.array_equal(gh_test,te) and np.array_equal(gh_common,te[co])
        for name,idx in [("train",tr),("val",va),("test",te)]:
            assert np.array_equal(gh_splits[name][1],glob[idx])
            np.testing.assert_allclose(gh_splits[name][0],obj.splits[name][0],rtol=1e-5,atol=1e-6)
        print(cid,"AlignFed and FedGH data split/labels/features verified")
    print("PASS: all six restored AlignFed and FedGH data loaders; no training executed.")
