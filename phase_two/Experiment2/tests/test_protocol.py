"""CPU-only synthetic tests; no fake scientific results."""
import ast,tempfile,unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import fixed_protocol as fp
import numpy as np
import pandas as pd
class ProtocolTest(unittest.TestCase):
    def test_manifest_and_loader(self):
        old=(fp.DATA,fp.SPLITS,fp.EXPECTED_ROWS)
        with tempfile.TemporaryDirectory() as d:
            try:
                fp.DATA=Path(d)/"data";fp.DATA.mkdir()
                fp.SPLITS=Path(d)/"splits";fp.EXPECTED_ROWS=200
                rng=np.random.default_rng(7)
                for i,c in enumerate(fp.CLIENTS):
                    df=pd.DataFrame(rng.normal(size=(200,77)),columns=[f"f{j}" for j in range(77)])
                    df["Attack"]=np.tile(fp.CLASSES,20);df["source_row_id"]=np.arange(200)+200*i;df["Label"]=1
                    df.to_csv(fp.dataset_path(c),index=False)
                fp.check_all(True);fp.check_all()
                for c in fp.CLIENTS:
                    result=fp.load_data(c,Path(d)/"outputs"/c)
                    self.assertEqual([len(x) for x in result[:6]],[140,30,30,140,30,30])
                    self.assertEqual(result[0].shape,(140,77,1))
                    np.testing.assert_allclose(result[0].mean(axis=0),0,atol=1e-6)
                    self.assertEqual(set(result[-1]),set(range(10)))
                path=fp.dataset_path("client1");df=pd.read_csv(path);df.iloc[:-1].to_csv(path,index=False)
                with self.assertRaisesRegex(ValueError,"expected 200"):fp.check_all()
                df.to_csv(path,index=False)
                df.loc[0,"f0"]+=1;df.to_csv(path,index=False)
                with self.assertRaisesRegex(ValueError,"dataset/split changed"):fp.check_all()
                df.loc[0,"source_row_id"]=200;df.to_csv(path,index=False)
                with self.assertRaisesRegex(ValueError,"overlap"):fp.check_all()
            finally:fp.DATA,fp.SPLITS,fp.EXPECTED_ROWS=old
    def test_client_identity(self):
        for method,prefix in (("Standalone","standalone_client"),("Fedproto","fedproto_client"),("PFTL","pftl_client")):
            for i in range(1,10):
                p=fp.EXP/method/f"{prefix}{i}.py"
                t=ast.parse(p.read_text())
                assignment=next(a for a in t.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and a.targets[0].id=="CLIENT_ID")
                self.assertEqual(ast.literal_eval(assignment.value),f"client{i}")
                self.assertIn("fp.load_data(CLIENT_ID, OUT_DIR)",p.read_text())
if __name__=="__main__":unittest.main()
