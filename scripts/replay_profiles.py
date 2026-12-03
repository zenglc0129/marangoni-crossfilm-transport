"""Recompute the three validity tests on 165 sampled states from archived 2D fields."""
import hashlib
from pathlib import Path
import sys
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.solver.transmembrane_1d import make_sz_grid

OUT = ROOT / "_reproduced_outputs" / "profiles"
OUT.mkdir(exist_ok=True, parents=True)
VER = ROOT / "data/verification"
states = pd.read_csv(VER / "p0_04_homog_front_165states.csv")
reg = pd.read_csv(VER / "c_error_budget_and_regime_map.csv")
assert len(states) == len(reg) == 165
assert states[["case_id","zone"]].equals(reg[["case_id","zone"]])
np.testing.assert_allclose(states.t_tilde, reg.t_tilde, atol=1e-10, rtol=0)
pairs = pd.read_csv(ROOT / "data/profile_replay/pairs.csv")
profiles = pairs.pivot(index="case_id", columns="mode", values="profile_path")
sources = {case: (ROOT / row.shear, ROOT / row.plug) for case,row in profiles.iterrows()}
assert set(sources) == set(states.case_id)
assert pairs.groupby("profile_path").reference_path.nunique().eq(1).all()

checks=[]
for entry in pairs.drop_duplicates("profile_path").itertuples():
    archive = ROOT / entry.reference_path
    replay = ROOT / entry.profile_path
    with h5py.File(archive) as ref, h5py.File(replay) as got:
        errors={}
        for key in ('r_centers','s_centers','t','r_f_grad_sigma','h_min','h_hist','u_hist','U2_hist','theta_hist','cbar_hist','cmid_hist','cs_hist'):
            np.testing.assert_allclose(got[key][:],ref[key][:],rtol=0,atol=1e-5,err_msg=f'{archive.name} {key}')
            errors[key]=float(np.max(np.abs(got[key][:]-ref[key][:])))
        c=got['c_profiles'][:]
        assert c.dtype==np.float64 and np.isfinite(c).all()
        grid=make_sz_grid(Nz=c.shape[2],beta=2.5)
        np.testing.assert_allclose(grid.s_centers,got['s_centers'][:],rtol=0,atol=1e-14)
        np.testing.assert_allclose(c[:,:,0],got['cmid_hist'][:].T,rtol=0,atol=1e-14)
        np.testing.assert_allclose(2*np.sum(c*grid.ds,axis=2),got['cbar_hist'][:].T,rtol=0,atol=1e-14)
        assert entry.max_rel_mass_err<=1e-8 and entry.max_rel_surf_err<=1e-8
        assert np.min(c)>=-1e-12
        checks.append(dict(run_id=replay.stem,max_abs_history_difference=max(errors.values()), max_rel_liquid_mass_error=entry.max_rel_mass_err,max_rel_surfactant_mass_error=entry.max_rel_surf_err,min_c=float(np.min(c)),snapshot_count=len(c),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),profile_replay_sha256=hashlib.sha256(replay.read_bytes()).hexdigest()))
pd.DataFrame(checks).to_csv(OUT/'archive_comparison.csv',index=False)

rows=[]
for case,group in states.groupby('case_id',sort=False):
    path,plug=sources[case]
    with h5py.File(path) as f,h5py.File(plug) as p:
        r,t,rf=(f[key][:] for key in ('r_centers','t','r_f_grad_sigma'))
        c=f['c_profiles'][:]
        ds=make_sz_grid(Nz=c.shape[2],beta=2.5).ds
        for row in group.itertuples():
            it=int(np.argmin(abs(t-row.t_tilde)))
            np.testing.assert_allclose(t[it],row.t_tilde,rtol=0,atol=1e-9)
            np.testing.assert_allclose(rf[it],row.rf_grad,rtol=0,atol=1e-5)
            fraction={'Core_0p25rf':.25,'Mid_0p55rf':.55,'Rim_1p00rf':1.0}[row.zone]
            ir=int(np.argmin(abs(r-fraction*rf[it])))
            profile=c[it,ir,:]
            cb=float(2*np.dot(profile,ds))
            cs=float(f['cs_hist'][ir,it])
            delta=float(profile[0]-cs)/cb
            np.testing.assert_allclose([cb,profile[0],cs,delta],[row.cb,row.cm,row.cs,row.delta_signed],rtol=0,atol=1e-5)
            limits=np.append(profile,cs)
            d_range=float(np.ptp(limits)/cb)
            d_rms=float(np.sqrt(2*np.dot((profile-cb)**2,ds))/cb)
            u=f['u_hist'][:,it]
            U2=float(f['U2_hist'][ir,it])
            s_shear=0.25*abs(U2)/max(abs(u[ir]),0.1*max(abs(u)),1e-3)
            h_plug=float(p['h_hist'][ir,it])
            dh_rel=abs(float(f['h_hist'][ir,it])-h_plug)/max(abs(h_plug),1e-9)
            rf_plug=float(p['r_f_grad_sigma'][it])
            drf_rel=abs(rf[it]-rf_plug)/max(abs(rf_plug),1e-6)
            t2=bool(s_shear<=.05)
            t3=bool(dh_rel<=.05 and drf_rel<=.05)
            assert t2==bool(row.T2) and t3==bool(row.T3)
            signed_pass=abs(delta)<=.05
            assert signed_pass==bool(row.T1_signed)
            range_pass=d_range<=.05
            if signed_pass and not range_pass:
                positions = np.append(f['s_centers'][:], .5)
                kinds = ['layer_centre'] * len(profile) + ['interface']
                pd.DataFrame(dict(location=kinds, s=positions, c=limits)).to_csv(OUT/'rim_false_pass_profile.csv', index=False)
            rows.append(dict(case_id=case,zone=row.zone,t_tilde=t[it],r=r[ir],cb=cb,cm=profile[0],cs=cs,delta_signed=delta,delta_range=d_range,delta_rms=d_rms,abs_diff_cm_cs=abs(profile[0]-cs),T1_signed=signed_pass,T1_range=range_pass,S_shear=s_shear,dh_shear_rel_err=dh_rel,drf_shear_rel_err=drf_rel,T2=t2,T3=t3,signed_false_pass=signed_pass and not range_pass,joint_signed=signed_pass and t2 and t3,joint_range=range_pass and t2 and t3))
result=pd.DataFrame(rows)
assert len(result)==165
result.to_csv(OUT/'shear_full_profile_replay_165states.csv',index=False)
result[result.signed_false_pass].to_csv(OUT/'signed_false_passes.csv',index=False)
for label,d in [('All',result),*result.groupby('zone',sort=False)]:
    possible=d.T1_range & d.T2
    print(label,len(d),d[['T1_signed','T1_range','signed_false_pass','joint_signed','joint_range']].sum().to_dict(),'P(T3|T1_range & T2) numerator/denominator',int(d.joint_range.sum()),int(possible.sum()))
print('history errors',pd.DataFrame(checks).max_abs_history_difference.max())
print('false pass rows')
print(result[result.signed_false_pass][['case_id','zone','t_tilde','delta_signed','delta_range']].to_string(index=False))

