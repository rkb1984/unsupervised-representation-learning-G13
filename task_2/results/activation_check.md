# Task 2 supplementary check: hidden activation and learning rate

This check was run after the main Task 2 notebook, to confirm that the Task 2 results do not depend on the choice of hidden activation. It is supplementary and does not replace the notebook results.

**Setup.** MNIST, same preprocessing and 45,000 / 5,000 fit/validation split as the notebook (seed 42). Architecture 784 → 28 → 784, sigmoid output, MSE loss, Adam with learning rate 1e-3, batch 128, up to 300 epochs, early stopping (patience 15) and ReduceLROnPlateau (factor 0.5, patience 5, floor 1e-5). Selection is by validation MSE. Test PSNR and held-out logistic-regression accuracy are shown for reference only. Run on CPU (TensorFlow 2.21), single seed.

| Hidden activation | Epochs run | Best val MSE | Test PSNR (dB) | Held-out accuracy |
|---|---:|---:|---:|---:|
| sigmoid (lr 1e-3) | 300 | 0.0394 | 14.41 | 74.12% |
| ReLU | 300 | 0.0118 | 20.23 | 89.51% |
| tanh | 300 | 0.0123 | 19.97 | 88.96% |
| linear | 75 | 0.0117 | 20.29 | 89.46% |
| **notebook: sigmoid (lr 3e-3, batch 64, 400 epochs)** | 400 | 0.0118 | 20.21 | 89.41% |

**Reading.**

- With a well-chosen learning rate, every hidden activation lands at about the same place (validation MSE ≈ 0.012, PSNR ≈ 20.2 dB, accuracy ≈ 89.5%). The Task 2 conclusions do not depend on using sigmoid.
- Sigmoid hidden units with lr 1e-3 stay on the "mean image" plateau (validation MSE 0.039). This shows up in the validation loss, which is why the notebook moved to lr 3e-3 and batch 64. No test data is needed for that decision.
- The linear-hidden model still beats PCA (20.29 vs 18.07 dB) because its sigmoid output layer keeps reconstructions in [0, 1], while PCA has to be clipped afterwards.

## Script

```python
import os, sys; os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"
import numpy as np, tensorflow as tf, time
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
SEED=42
def load(n):
    d=np.load(f'/tmp/data/{n}_pp.npz'); return d['Xtr'],d['ytr'],d['Xte'],d['yte']
def psnr(a,b):
    return float((-10*np.log10(np.mean((a.astype(np.float64)-b)**2,axis=1))).mean())
def probe(Ztr,ytr,Zte,yte):
    c=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=2000)); c.fit(Ztr,ytr); return float((c.predict(Zte)==yte).mean())

ds=sys.argv[1]; act=sys.argv[2]; lr=float(sys.argv[3]); bs=int(sys.argv[4]); ep=int(sys.argv[5])
Xtr,ytr,Xte,yte=load(ds)
tf.keras.utils.set_random_seed(SEED)
Xf,Xv=train_test_split(Xtr,test_size=0.1,random_state=SEED)
inp=keras.Input((784,))
h=layers.Dense(28,activation=act)(inp); out=layers.Dense(784,activation="sigmoid")(h)
ae=keras.Model(inp,out); enc=keras.Model(inp,h)
ae.compile(keras.optimizers.Adam(lr),"mse")
cb=[keras.callbacks.EarlyStopping(patience=15,restore_best_weights=True,min_delta=1e-6),keras.callbacks.ReduceLROnPlateau(factor=0.5,patience=5,min_lr=1e-5)]
t=time.time(); h_=ae.fit(Xf,Xf,validation_data=(Xv,Xv),epochs=ep,batch_size=bs,callbacks=cb,verbose=0)
vl=h_.history['val_loss']; best=int(np.argmin(vl))+1
R=ae.predict(Xte,batch_size=2048,verbose=0)
acc=probe(enc.predict(Xtr,batch_size=2048,verbose=0),ytr,enc.predict(Xte,batch_size=2048,verbose=0),yte)
print(f"{ds} act={act} lr={lr} bs={bs}: epochs={len(vl)} best={best} val={min(vl):.5f} testPSNR={psnr(Xte,R):.3f} acc={acc:.4f} t={time.time()-t:.0f}s",flush=True)
```

Run as `python t2.py mnist <activation> 1e-3 128 300`, with `load()` pointed at preprocessed arrays made by the notebook's `load_dataset`.
