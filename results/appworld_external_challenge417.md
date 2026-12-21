# AppWorld External Baselines Summary (`colab_v7_aw_external_challenge417_20261221_r1`, split=`test_challenge`)

| Arm | Train TGC | Pool Size | TGC (SR) | SGC | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `pair_cos (>=0.7)` | `emp/err` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `v7_aw_ext_ace` (ACE (no-GT, empty-start)) | 44/90 | 214 | **99/417 (23.74%)** | 12/139 (8.63%) | 18.45 | 15.0/18.4 | 92.81 | - | 73/0 |
| `v7_aw_ext_rb` (ReasoningBank (append-only, Q3)) | 37/90 | 266 | **72/417 (17.27%)** | 8/139 (5.76%) | 22.65 | 21.4/22.6 | 55.55 | 0.708 (56.0%) | 15/0 |
