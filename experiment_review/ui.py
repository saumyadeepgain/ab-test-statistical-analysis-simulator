"""Optional Streamlit view; import only the independent aggregate engine."""
import json
from .engine import Endpoint, review_fixed_horizon

def render_fixed_horizon(st):
    st.subheader("Fixed-horizon decision review · synthetic input")
    st.caption("A separate conservative review for binary benefit and adverse guardrails. Does not change other simulator methods. No live telemetry or approvals.")
    with st.form("fixed_horizon_review"):
        st.markdown("**1. Predeclared plan and assigned unique users**")
        col=st.columns(2)
        with col[0]:
            planned_c=st.number_input("Minimum planned control users",1,10_000_000,10000,key="fh_plan_c")
            nc=st.number_input("Observed control users",1,10_000_000,12000,key="fh_nc")
        with col[1]:
            planned_t=st.number_input("Minimum planned treatment users",1,10_000_000,10000,key="fh_plan_t")
            nt=st.number_input("Observed treatment users",1,10_000_000,12000,key="fh_nt")
        alpha=st.number_input("Family error budget (%)",0.1,20.0,5.0,step=0.1,key="fh_alpha")
        assignment=st.number_input("Planned treatment probability (%)",0.1,99.9,50.0,step=0.1,key="fh_assignment")
        srm=st.number_input("SRM threshold (%)",0.0001,5.0,0.1,step=0.0001,format="%.4f",key="fh_srm")
        st.markdown("**2. Primary benefit; margin separate from MDE**")
        pp=st.number_input("Minimum worthwhile absolute increase (percentage points)",0.0,100.0,1.0,step=0.1,key="fh_primary_margin")
        c=st.columns(2)
        with c[0]: primary_c=st.number_input("Primary control events",0,10_000_000,1200,key="fh_pc")
        with c[1]: primary_t=st.number_input("Primary treatment events",0,10_000_000,1800,key="fh_pt")
        st.markdown("**3. Two adverse guardrails (events are undesirable)**")
        guards=[]
        for index,(name,x,y) in enumerate([("Support complaints",240,250),("Refund requests",120,125)]):
            margin=st.number_input(f"{name}: maximum tolerated increase (pp)",0.0,100.0,1.0,step=0.1,key=f"fh_gm{index}")
            co=st.columns(2)
            with co[0]: gc=st.number_input(f"{name}: control events",0,10_000_000,x,key=f"fh_gc{index}")
            with co[1]: gt=st.number_input(f"{name}: treatment events",0,10_000_000,y,key=f"fh_gt{index}")
            guards.append(Endpoint(name,gc,gt,margin/100))
        final=st.checkbox("For this exercise, assert plan was fixed before outcomes and this is the single planned final read",value=False,key="fh_final")
        submit=st.form_submit_button("Evaluate synthetic decision")

    if submit:
        try:
            result=review_fixed_horizon(control_users=nc,treatment_users=nt,min_control_users=planned_c,min_treatment_users=planned_t,
                         treatment_allocation=assignment/100,family_alpha=alpha/100,srm_alpha=srm/100,
                         primary=Endpoint("Primary success",primary_c,primary_t,pp/100),guardrails=guards,final_read=final)
        except (ValueError,ArithmeticError) as e:
            st.session_state.pop("fh_result",None)
            st.error(str(e));return
        st.session_state["fh_result"]=result
    result=st.session_state.get("fh_result")
    if result is None:
        st.info("Submit a fixed-horizon aggregate scenario. With no final-read assertion, the review cannot advance.")
        return
    st.caption("Last submitted scenario (edit and evaluate again to refresh).")
    st.write(result["decision"].replace("_"," "))
    st.write(result["reason"])
    if result["decision"] in ("INVALID_ALLOCATION","HOLD_INCOMPLETE"):
        st.warning("Do not interpret outcome metrics for a launch decision until allocation and the fixed read are valid.")
    st.metric("Allocation SRM p-value",f"{result['allocation']['srm_p_value']:.6g}")
    st.caption(f"Simultaneous conservative family coverage at least {100*result['inference']['family_confidence_at_least']:.1f}% under stated assumptions; not a sequential design.")
    if result["decision"] not in ("INVALID_ALLOCATION","HOLD_INCOMPLETE"):
        st.table([{"Metric":r["name"],"Control":f"{r['control_rate']:.2%}","Treatment":f"{r['treatment_rate']:.2%}",
                   "Δ (pp)":f"{100*r['difference']:+.3f}","Bounds (pp)":f"[{100*r['lower']:+.3f}, {100*r['upper']:+.3f}]",
                   "Margin (pp)":f"{100*r['margin']:.2f}","Assessment":r["assessment"]} for r in result["metrics"]])
    st.caption("Aggregate binary outcomes require one observation per assigned independent user, identical complete denominators, and margins and endpoints fixed in advance. A passing SRM check does not establish telemetry validity. Do not reuse these bounds for peeking.")
    export=result if result["decision"] not in ("INVALID_ALLOCATION","HOLD_INCOMPLETE") else {**result,"metrics":[]}
    st.download_button("Download synthetic decision JSON",data=json.dumps(export,indent=2,allow_nan=False),file_name="fixed_horizon_review.json",mime="application/json")
