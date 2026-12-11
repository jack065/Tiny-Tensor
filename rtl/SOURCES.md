# Vendored RTL

Unmodified copies of the three Tiny Tapeout projects' `src/project.v`, used by
`rtl_check/` to replay golden-model stimulus traces through Icarus Verilog.

| File | Top module | Source repository | Commit |
| :--- | :--- | :--- | :--- |
| `tile1_mxfp4_quant.v` | `tt_um_mxfp4_quant` | `jack065/tinytapeout_MXFP4_Quantizer` | `8074862` |
| `tile2_tensor_core.v` | `tt_um_mxfp4_tensor_core` | `jack065/tinytapeout_4x4_systolic_array` | `11a768a` |
| `tile3_vector_sfu.v` | `tt_um_vector_sfu` | `jack065/tinytapeout_vector_sfu` | `0bab476` |

If the RTL changes, re-copy it and rerun `python rtl_check/run_rtl_check.py`.
