# SGLang 0.5.17 patch stack

13 patches against the published SGLang 0.5.17 wheel ([release files](https://pypi.org/project/sglang/0.5.17/#files)).
Each applies with `patch -p2` from the wheel root (paths start with `python/sglang/`). The `_v0523` suffix in some
file names is historical; all 13 are verified against 0.5.17.

Apply in exact order: `pr6 -> pr7 -> pr10 -> pr9 -> pr11 -> pr4 -> pr8 -> pr1 -> pr12 -> pr13 -> pr14 -> pr15 -> pr16`

Check them (needs GNU patch; on Linux x86-64 with Python 3.12):

```bash
pip download sglang==0.5.17 --no-deps -d /tmp/sglang-wheel
python3 verify_wheel.py /tmp/sglang-wheel/sglang-0.5.17-*.whl
```

See [../README.md](../README.md) for what each patch changes.
