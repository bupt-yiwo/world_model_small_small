```python
export CHEMR_WM_DEVICE=cuda
export CHEMR_WM_NUM_THREADS=1

cd chemr-world-model-demo/01_wm_basics
python collect_data.py
python smoke_test.py
python train.py
python evaluate.py

cd chemr-world-model-demo/02_toy_chem_world
python collect_data.py
python smoke_test.py
python train.py
python evaluate.py
```

