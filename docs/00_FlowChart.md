# Current workflow

Raw CodeAlpaca data -> chat formatting -> cleaning -> fixed train/validation/test splits -> resource-limited SFT -> reviewed preference candidates -> DPO -> held-out comparison -> unquantized adapter merge -> merged Hub model -> Modal -> FastAPI -> Streamlit.

DPO continues training the SFT-initialized policy adapter. The corrected source keeps a separate frozen copy of the SFT adapter as the reference; it does not add a second active adapter on top of the first. The saved 200-pair experiment predates this correction and has not been rerun.

For code changes: notebook experiments and tests -> source export -> current documentation. Historical model measurements remain historical until GPU evaluation is rerun.
