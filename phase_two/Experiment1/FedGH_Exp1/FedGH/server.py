#!/usr/bin/env python3
"""FedGH server/orchestrator for six separate client modules (single-process simulation)."""
from client_common import *
def main():
    from client1 import Client1
    from client2 import Client2
    from client3 import Client3
    from client4 import Client4
    from client5 import Client5
    from client6 import Client6
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset-dir',default=str(fp.DATA))
    ap.add_argument('--mapping',default=str(fp.MAPPING))
    ap.add_argument('--output-dir',default=str(Path(__file__).resolve().parent/'results'))
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--rounds',type=int,default=20)
    ap.add_argument('--local-epochs',type=int,default=1)
    ap.add_argument('--header-epochs',type=int,default=5)
    ap.add_argument('--batch-size',type=int,default=None,help='Override original per-client batch sizes')
    ap.add_argument('--embedding-dim',type=int,default=8)
    ap.add_argument('--num-global-classes',type=int,default=61)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--header-lr',type=float,default=.001)
    ap.add_argument('--test-fraction',type=float,default=.15)
    ap.add_argument('--val-fraction',type=float,default=.15)
    ap.add_argument('--label-column',default='local_label_id')
    args=ap.parse_args()
    os.environ.setdefault('TF_DETERMINISTIC_OPS','1')
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu,True)
    out=Path(args.output_dir)/f'seed_{args.seed}'
    if (out/'COMPLETE').exists():raise SystemExit(f'Already completed: {out}')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metadata.json').exists(): raise FileExistsError(f'Partial or previous run: {out}')
    if args.rounds<1 or args.local_epochs<1 or args.header_epochs<1: raise ValueError('Epochs and rounds must be positive')
    if args.test_fraction!=.15 or args.val_fraction!=.15 or args.label_column!='local_label_id': raise ValueError('Fixed protocol requires 70/15/15 and local_label_id')
    mapping=json.loads(Path(args.mapping).read_text())
    if mapping!=json.loads(fp.MAPPING.read_text()):raise ValueError('Use canonical Experiment1 mapping')
    clients=[cls(args.dataset_dir,mapping,args,tf) for cls in (Client1,Client2,Client3,Client4,Client5,Client6)]
    header=tf.keras.layers.Dense(args.num_global_classes,name='server_global_header')
    header(tf.zeros((1,args.embedding_dim)))
    opt=tf.keras.optimizers.Adam(learning_rate=args.header_lr)
    (out/'metadata.json').write_text(json.dumps({**vars(args),'dataset_files':DATASETS,'client_architectures':ARCH,'client_batches':BATCH,'backend':'TensorFlow CNN'},indent=2))
    for rnd in range(1,args.rounds+1):
        start=time.monotonic(); uploads=[]
        for c in clients:
            if rnd==1:c.header.set_weights(header.get_weights())
            loss=c.local_train();protos=c.prototypes()
            uploads.extend((c.idx,k,z,n) for k,z,n in protos)
            # Logical payload only: float32 mean vectors + int64 global ID; no metadata/polling.
            up=sum(z.nbytes+8 for _,z,_ in protos)
            down=sum(w.nbytes for w in header.get_weights())*(2 if rnd==1 else 1) # initial plus post-round broadcasts
            append_csv(out/'communication.csv',dict(seed=args.seed,round=rnd,client=c.idx,upload_bytes=up,download_bytes=down,total_bytes=up+down,prototype_count=len(protos)))
            append_csv(out/f'client{c.idx}'/'communication.csv',dict(seed=args.seed,round=rnd,client=c.idx,upload_bytes=up,download_bytes=down,total_bytes=up+down,prototype_count=len(protos)))
            append_csv(out/'training_metrics.csv',dict(seed=args.seed,round=rnd,client=c.idx,training_loss=loss))
            append_csv(out/f'client{c.idx}'/'training_metrics.csv',dict(seed=args.seed,round=rnd,client=c.idx,training_loss=loss))
        Z=tf.convert_to_tensor(np.stack([z for _,_,z,_ in uploads]),dtype=tf.float32)
        Y=tf.convert_to_tensor([k for _,k,_,_ in uploads],dtype=tf.int64)
        for _ in range(args.header_epochs):
            with tf.GradientTape() as tape:
                logits=header(Z,training=True)
                server_loss=tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(Y,logits,from_logits=True))
            gradients=tape.gradient(server_loss,header.trainable_variables)
            opt.apply_gradients(zip(gradients,header.trainable_variables))
        for c in clients:
            c.header.set_weights(header.get_weights())
            m,_=c.evaluate('val')
            append_csv(out/'validation_metrics.csv',dict(seed=args.seed,round=rnd,client=c.idx,**m))
            append_csv(out/f'client{c.idx}'/'validation_metrics.csv',dict(seed=args.seed,round=rnd,client=c.idx,**m))
        append_csv(out/'runtime.csv',dict(seed=args.seed,round=rnd,elapsed_seconds=time.monotonic()-start,server_header_loss=float(server_loss.numpy())))
        print(f'seed={args.seed} round={rnd}/{args.rounds} server_loss={float(server_loss.numpy()):.4f}',flush=True)
    for c in clients:
        m,(y,p,pr,re,f,s)=c.evaluate('test')
        comm=pd.read_csv(out/f'client{c.idx}'/'communication.csv')
        append_csv(out/'final_metrics.csv',dict(seed=args.seed,client_id=f'client{c.idx}',rounds=args.rounds,method='FedGH',train_samples=len(c.splits['train'][1]),validation_samples=len(c.splits['val'][1]),test_samples=len(y),upload_bytes=int(comm.upload_bytes.sum()),download_bytes=int(comm.download_bytes.sum()),total_communication_bytes=int(comm.total_bytes.sum()),**m))
        append_csv(out/f'client{c.idx}'/'final_metrics.csv',dict(seed=args.seed,client_id=f'client{c.idx}',rounds=args.rounds,method='FedGH',train_samples=len(c.splits['train'][1]),validation_samples=len(c.splits['val'][1]),test_samples=len(y),upload_bytes=int(comm.upload_bytes.sum()),download_bytes=int(comm.download_bytes.sum()),total_communication_bytes=int(comm.total_bytes.sum()),**m))
        for k,pp,rr,ff,ss in zip(c.allowed,pr,re,f,s):
            append_csv(out/'per_class_metrics.csv',dict(seed=args.seed,client=c.idx,global_id=k,precision=pp,recall=rr,f1=ff,support=int(ss)))
            append_csv(out/f'client{c.idx}'/'per_class_metrics.csv',dict(seed=args.seed,client=c.idx,global_id=k,precision=pp,recall=rr,f1=ff,support=int(ss)))
        pd.DataFrame(confusion_matrix(y,p,labels=c.allowed),index=c.allowed,columns=c.allowed).to_csv(out/f'client{c.idx}_confusion_matrix.csv')
        pd.DataFrame({'original_csv_row_id':c.test_indices,'true_global_id':y,'pred_global_id':p}).to_csv(out/f'client{c.idx}_predictions.csv',index=False)
        c.extractor.save_weights(str(out/f'client{c.idx}_extractor.weights.h5'))
    np.savez(out/'global_header.npz',*header.get_weights())
    (out/'COMPLETE').write_text('ok\n')
    print(f'Finished seed {args.seed}: {out}',flush=True)
if __name__=='__main__':main()
