function result = spm12_bratop(config_file)
% BraTop single-trial LS-S preprocessing.
% Requires actual acquisition metadata, event logs, T1/TPM and visual MNI ROI.
% Per-run realign/coreg; target+all-other LS-S; no spatial smoothing.
cfg=jsondecode(fileread(config_file)); cfg=bratop_spm_helpers('normalize',cfg);
bratop_spm_helpers('validate',cfg);
assert(exist('spm','file')==2,'BraTop:SPMUnavailable','SPM12 is not on MATLAB path');
assert(contains(spm('Ver'),'SPM12'),'BraTop:SPMVersion','Expected SPM12');
assert(~isfolder(cfg.output_dir),'BraTop:OutputExists','Use a new output directory');
mkdir(cfg.output_dir); copyfile(config_file,fullfile(cfg.output_dir,'resolved_config.json'));
spm('Defaults','fMRI'); spm_jobman('initcfg');
[sv,sr]=spm('Ver');
runtime=struct('spm_version',sv,'spm_revision',sr,'spm_path',spm('Dir'), ...
    'matlab_version',version,'computer',computer,'executed_at',datestr(now,30), ...
    'config_sha256',H('sha256',config_file),'protocol_id',cfg.protocol_id);
H('json',fullfile(cfg.output_dir,'runtime.json'),runtime);
anatomy=fullfile(cfg.output_dir,'anatomy');
t1=H('copy_nifti',cfg.t1,anatomy,'t1.nii');
segmented=false;
deformation=''; wm_probability=''; csf_probability='';
nr=numel(cfg.runs); run_results=cell(nr,1); all_beta_files={}; all_response_records={};
for r=1:nr
    run=cfg.runs(r); participant=H('participant',run);
    folder=fullfile(cfg.output_dir,sprintf('run_%03d',r)); mkdir(folder);
    H('json',fullfile(folder,'input_run.json'),run);
    H('json',fullfile(folder,'source_hashes.json'),struct('bold_sha256',H('sha256',run.bold), ...
        'acquisition_metadata_sha256',H('sha256',run.acquisition_metadata_file), ...
        'events_source_sha256',H('sha256',run.events_source_file)));
    raw=H('copy_nifti',run.bold,folder,'source.nii'); V=spm_vol(raw);
    assert(numel(V)>cfg.discard_scans && V(1).dim(3)==48,'BraTop:Acquisition','Expected 48 slices and >5 volumes');
    vox=sqrt(sum(V(1).mat(1:3,1:3).^2,1));
    assert(max(abs(vox-[3 3 3]))<1e-3,'BraTop:VoxelSize','Input voxels do not match 3 mm protocol');
    retained=fullfile(folder,'retained.nii');
    for j=cfg.discard_scans+1:numel(V)
        v=V(j); y=spm_read_vols(v); v.fname=retained; v.n=[j-cfg.discard_scans 1];
        v.dt=[16 0]; v.pinfo=[1;0;0]; spm_write_vol(v,y);
    end
    scans=cellstr(spm_select('expand',retained)); n_scans=numel(scans);
    events=H('events',run,cfg,n_scans);
    original_volumes=cfg.discard_scans:(numel(V)-1); % zero-based raw-volume IDs
    % Independent per-run realignment: exactly one session in this batch.
    clear matlabbatch;
    matlabbatch{1}.spm.spatial.realign.estwrite.data={scans};
    matlabbatch{1}.spm.spatial.realign.estwrite.eoptions=struct( ...
        'quality',0.9,'sep',4,'fwhm',5,'rtm',1,'interp',2,'wrap',[0 0 0],'weight','');
    matlabbatch{1}.spm.spatial.realign.estwrite.roptions=struct( ...
        'which',[2 1],'interp',4,'wrap',[0 0 0],'mask',1,'prefix','r');
    H('run',matlabbatch,folder,'01_realign_independent_run');
    motion=load(fullfile(folder,'rp_retained.txt'));
    assert(isequal(size(motion),[n_scans 6]) && all(isfinite(motion(:))), ...
        'BraTop:Motion','Expected finite retained-scan-by-6 motion array');
    [motion24,fd,spikes,qc]=bratop_spm_helpers('motion',motion,cfg.motion_qc);
    qc.participant_id=participant; qc.run_id=run.run_id; qc.run_role=run.run_role;
    qc.raw_scans=numel(V); qc.retained_scans=n_scans;
    qc.original_zero_based_volume_indices=original_volumes; qc.n_input_trials=numel(run.events);
    H('json',fullfile(folder,'motion_qc.json'),qc);
    writematrix(fd,fullfile(folder,'framewise_displacement_mm.tsv'),'Delimiter','tab');
    summary=struct('participant_id',participant,'subject_id',participant,'run_id',run.run_id, ...
        'run_role',run.run_role,'qc',qc,'functional_file','','trial_beta_files',{{}}, ...
        'source_volumes',original_volumes,'n_trials_accepted',0,'response_partition_counts',struct());
    summary.observed_response_partition_counts=H('counts',{events.response_partition});
    if qc.excluded
        H('json',fullfile(folder,'excluded_events.json'),run.events);
        excluded_records=cell(numel(events),1);
        for e=1:numel(events)
            entry=events(e); entry.subject_id=participant; entry.participant_id=participant; entry.run_id=run.run_id;
            entry.stimulus_id=entry.image_id; entry.category=entry.category_id; entry.structure=entry.structure_id;
            entry.split=entry.response_partition; entry.task='single'; entry.task_type='single';
            entry.acquisition_phase=run.run_role; entry.acquisition_id=char(string(entry.trial_id));
            entry.sample_id=strjoin({participant,char(string(run.run_id)),char(string(entry.trial_id))},'::');
            entry.qc_status='excluded'; entry.beta_path=''; entry.beta_file='';
            entry.protocol_id=cfg.protocol_id; entry.source_volumes=original_volumes;
            entry.selected_seen_test=strcmp(entry.response_partition,'seen_test');
            entry.motion_qc_file=fullfile(folder,'motion_qc.json');
            excluded_records{e}=entry;
        end
        H('json',fullfile(folder,'all_response_records.json'),excluded_records);
        all_response_records=[all_response_records;excluded_records]; %#ok<AGROW>
        H('json',fullfile(folder,'run_result.json'),summary); run_results{r}=summary;
        continue;
    end
    % Conditional acquisition verified against actual recorded slice timings.
    clear matlabbatch;
    matlabbatch{1}.spm.temporal.st.scans={cellstr(spm_select('expand',spm_file(retained,'prefix','r')))};
    matlabbatch{1}.spm.temporal.st.nslices=48;
    matlabbatch{1}.spm.temporal.st.tr=2;
    matlabbatch{1}.spm.temporal.st.ta=2-2/48;
    matlabbatch{1}.spm.temporal.st.so=1:48;
    matlabbatch{1}.spm.temporal.st.refslice=25;
    matlabbatch{1}.spm.temporal.st.prefix='a';
    H('run',matlabbatch,folder,'02_slice_timing');
    ascans=cellstr(spm_select('expand',spm_file(retained,'prefix','ar')));
    % THIS run's mean EPI -> individual T1; never a cross-run mean reference.
    clear matlabbatch;
    matlabbatch{1}.spm.spatial.coreg.estimate.ref={t1};
    matlabbatch{1}.spm.spatial.coreg.estimate.source={spm_file(retained,'prefix','mean')};
    matlabbatch{1}.spm.spatial.coreg.estimate.other=ascans;
    matlabbatch{1}.spm.spatial.coreg.estimate.eoptions=struct('cost_fun','nmi','sep',[4 2], ...
        'fwhm',[7 7],'tol',[0.02 0.02 0.02 0.001 0.001 0.001 0.01 0.01 0.01 0.001 0.001 0.001]);
    H('run',matlabbatch,folder,'03_coregister_independent_run');
    % First accepted run reaches segmentation after coregistration. This T1-only
    % estimate is reused for every run and never uses functional test evidence.
    if ~segmented
        clear matlabbatch;
        matlabbatch{1}.spm.spatial.preproc.channel=struct('vols',{{t1}},'biasreg',0.001,'biasfwhm',60,'write',[0 1]);
        ngaus=[1 1 2 3 4 2];
        for t=1:6
            matlabbatch{1}.spm.spatial.preproc.tissue(t)=struct( ...
                'tpm',{{sprintf('%s,%d',cfg.tpm,t)}},'ngaus',ngaus(t),'native',[1 0],'warped',[0 0]);
        end
        matlabbatch{1}.spm.spatial.preproc.warp=struct('mrf',1,'cleanup',1, ...
            'reg',[0 0.001 0.5 0.05 0.2],'affreg','mni','fwhm',0,'samp',3,'write',[0 1]);
        H('run',matlabbatch,anatomy,'segment');
        deformation=spm_file(t1,'prefix','y_');
        % Same deformation; no second deformation estimation. Linear probabilities.
        clear matlabbatch;
        matlabbatch{1}.spm.spatial.normalise.write.subj.def={deformation};
        matlabbatch{1}.spm.spatial.normalise.write.subj.resample={spm_file(t1,'prefix','c2');spm_file(t1,'prefix','c3')};
        matlabbatch{1}.spm.spatial.normalise.write.woptions=struct('bb',cfg.mni_bounding_box,'vox',[3 3 3],'interp',1,'prefix','w');
        H('run',matlabbatch,anatomy,'normalize_tissue_probabilities');
        wm_probability=spm_file(t1,'prefix','wc2'); csf_probability=spm_file(t1,'prefix','wc3');
        segmented=true;
    end
    clear matlabbatch;
    matlabbatch{1}.spm.spatial.normalise.write.subj.def={deformation};
    matlabbatch{1}.spm.spatial.normalise.write.subj.resample=ascans;
    matlabbatch{1}.spm.spatial.normalise.write.woptions=struct( ...
        'bb',cfg.mni_bounding_box,'vox',[3 3 3],'interp',4,'prefix','w');
    H('run',matlabbatch,folder,'04_normalize_write');
    functional=spm_file(retained,'prefix','war');
    % NO smoothing job. Realign/Coreg fwhm are optimizer settings only.
    fscans=cellstr(spm_select('expand',functional)); reference=fscans{1};
    mask_dir=fullfile(folder,'masks'); mkdir(mask_dir);
    roi_source=H('copy_nifti',cfg.visual_roi.mask,mask_dir,'roi_labels_mni.nii');
    roi_resliced=H('reslice',roi_source,reference,0,mask_dir,'roi_nearest');
    vr=spm_vol(roi_resliced); labels=spm_read_vols(vr);
    visual_mask=ismember(labels,cfg.visual_roi.label_values(:)') & isfinite(labels);
    assert(any(visual_mask(:)),'BraTop:ROI','Visual ROI is empty after nearest-neighbor resampling');
    roi_path=fullfile(mask_dir,'visual_roi_binary.nii'); H('write_mask',vr,visual_mask,roi_path);
    wm_copy=H('copy_nifti',wm_probability,mask_dir,'wm_probability.nii');
    csf_copy=H('copy_nifti',csf_probability,mask_dir,'csf_probability.nii');
    wm_resliced=H('reslice',wm_copy,reference,1,mask_dir,'wm_linear');
    csf_resliced=H('reslice',csf_copy,reference,1,mask_dir,'csf_linear');
    vw=spm_vol(wm_resliced); vc=spm_vol(csf_resliced);
    wm=spm_read_vols(vw)>0.95; csf=spm_read_vols(vc)>0.95;
    assert(any(wm(:)) && any(csf(:)),'BraTop:Tissue','WM/CSF >0.95 masks must be nonempty');
    H('write_mask',vw,wm,fullfile(mask_dir,'wm_gt095.nii'));
    H('write_mask',vc,csf,fullfile(mask_dir,'csf_gt095.nii'));
    masks=struct('visual_roi',roi_path,'visual_voxels',nnz(visual_mask), ...
        'visual_source',cfg.visual_roi,'visual_source_sha256',H('sha256',cfg.visual_roi.mask), ...
        'wm_probability_threshold',0.95,'csf_probability_threshold',0.95, ...
        'wm_voxels',nnz(wm),'csf_voxels',nnz(csf), ...
        'discrete_interpolation','nearest','probability_interpolation','linear', ...
        'grid_shape',vr.dim,'grid_affine',vr.mat);
    H('json',fullfile(mask_dir,'provenance.json'),masks);
    tissue_signals=H('tissue_means',fscans,wm,csf,vr);
    nuisance=[motion24 tissue_signals spikes];
    assert(all(isfinite(nuisance(:))),'BraTop:Nuisance','Nonfinite nuisance value');
    nuisance_path=fullfile(folder,'nuisance_24motion_wm_csf_spikes.tsv');
    writematrix(nuisance,nuisance_path,'Delimiter','tab');
    names=[arrayfun(@(x)sprintf('motion_%d',x),1:6,'UniformOutput',false), ...
        arrayfun(@(x)sprintf('motion_diff_%d',x),1:6,'UniformOutput',false), ...
        arrayfun(@(x)sprintf('motion_squared_%d',x),1:6,'UniformOutput',false), ...
        arrayfun(@(x)sprintf('motion_diff_squared_%d',x),1:6,'UniformOutput',false), ...
        {'white_matter_mean','csf_mean'}, ...
        arrayfun(@(x)sprintf('spike_retained_scan_%d',x),find(fd>0.5)','UniformOutput',false)];
    H('json',fullfile(folder,'nuisance_columns.json'),struct('columns',{names}, ...
        'n_columns',size(nuisance,2),'n_rows',n_scans,'intercept_added',false, ...
        'global_signal_regression',false,'delete_spike_rows',false));
    H('json',fullfile(folder,'events_retained_time.json'),events);
    beta_files=cell(numel(events),1); spm_models=cell(numel(events),1);
    for e=1:numel(events)
        event=events(e); glm_dir=fullfile(folder,'lss',sprintf('trial_%04d',e)); mkdir(glm_dir);
        others=events([1:e-1 e+1:end]);
        assert(~isempty(others),'BraTop:LSS','LS-S requires other trials in the same run');
        spec=struct(); spec.dir={glm_dir}; spec.timing.units='secs'; spec.timing.RT=2;
        spec.timing.fmri_t=48; spec.timing.fmri_t0=25; spec.sess.scans=fscans;
        spec.sess.cond(1)=H('condition','target',event.onset_retained_seconds,event.duration_seconds);
        spec.sess.cond(2)=H('condition','other',[others.onset_retained_seconds],[others.duration_seconds]);
        spec.sess.multi={''}; spec.sess.regress=struct('name',{},'val',{});
        spec.sess.multi_reg={nuisance_path}; spec.sess.hpf=128;
        spec.fact=struct('name',{},'levels',{}); spec.bases.hrf.derivs=[0 0];
        spec.volt=1; spec.global='None'; spec.mthresh=0.8; spec.mask={roi_path}; spec.cvi='AR(1)';
        clear matlabbatch;
        matlabbatch{1}.spm.stats.fmri_spec=spec;
        H('run',matlabbatch,glm_dir,'01_lss_model_specification');
        spmmat=fullfile(glm_dir,'SPM.mat'); designed=load(spmmat,'SPM');
        design_rank=rank(full(designed.SPM.xX.X));
        assert(size(designed.SPM.xX.X,1)>design_rank,'BraTop:LSSDF','No residual degrees of freedom');
        clear matlabbatch;
        matlabbatch{1}.spm.stats.fmri_est.spmmat={spmmat};
        matlabbatch{1}.spm.stats.fmri_est.write_residuals=0;
        matlabbatch{1}.spm.stats.fmri_est.method.Classical=1; % SPM AR(1) / ReML
        H('run',matlabbatch,glm_dir,'02_lss_classical_estimation');
        loaded=load(spmmat,'SPM'); regressor_name='Sn(1) target*bf(1)';
        ix=find(strcmp(loaded.SPM.xX.name,regressor_name));
        assert(numel(ix)==1,'BraTop:BetaMapping','Target canonical-HRF beta is not unique');
        beta_path=loaded.SPM.Vbeta(ix).fname;
        if ~isfile(beta_path), beta_path=fullfile(glm_dir,beta_path); end
        assert(isfile(beta_path),'BraTop:MissingBeta','Missing target beta');
        entry=event; entry.subject_id=participant; entry.participant_id=participant; entry.run_id=run.run_id;
        entry.beta_path=beta_path; entry.beta_file=beta_path; entry.spm_model=spmmat;
        entry.beta_column_index_one_based=ix; entry.regressor_name=regressor_name;
        entry.split=event.response_partition; entry.qc_status='pass'; entry.task_type='single'; entry.task='single';
        entry.acquisition_phase=run.run_role; entry.acquisition_id=char(string(event.trial_id));
        entry.sample_id=strjoin({participant,char(string(run.run_id)),char(string(event.trial_id))},'::');
        entry.stimulus_id=event.image_id; entry.category=event.category_id; entry.structure=event.structure_id;
        entry.selected_seen_test=strcmp(event.response_partition,'seen_test');
        if isfield(event,'selected_seen_test'), entry.selected_seen_test=event.selected_seen_test; end
        entry.source_volumes=original_volumes; entry.run_role=run.run_role; entry.protocol_id=cfg.protocol_id;
        entry.glm_method='lss'; entry.estimation_method='SPM12_LSS_canonical_ReML_AR1';
        entry.shared_run_estimation=true; entry.nuisance_columns=size(nuisance,2);
        entry.independence_unit='acquisition_trial';
        entry.shared_run_policy='image_level_split_original_runs_main_test_run_independent';
        entry.visual_roi=roi_path; entry.motion_qc_file=fullfile(folder,'motion_qc.json');
        entry.design_rank=design_rank; entry.n_design_columns=size(loaded.SPM.xX.X,2);
        beta_files{e}=entry; spm_models{e}=spmmat;
        H('json',fullfile(glm_dir,'trial_provenance.json'),entry);
    end
    H('json',fullfile(folder,'trial_beta_files.json'),beta_files);
    H('json',fullfile(folder,'all_response_records.json'),beta_files);
    summary.functional_file=functional; summary.trial_beta_files=beta_files; summary.spm_models=spm_models;
    summary.visual_roi=roi_path; summary.n_trials_accepted=numel(beta_files);
    summary.response_partition_counts=H('counts',{events.response_partition});
    H('json',fullfile(folder,'run_result.json'),summary);
    run_results{r}=summary; all_beta_files=[all_beta_files;beta_files]; %#ok<AGROW>
    all_response_records=[all_response_records;beta_files]; %#ok<AGROW>
end
result=struct('protocol_id',cfg.protocol_id, ...
    'runtime',runtime,'runs',{run_results},'trial_beta_files',{all_beta_files}, ...
    'n_runs_input',nr,'n_runs_accepted',sum(cellfun(@(x)~x.qc.excluded,run_results)), ...
    'n_trials_accepted',numel(all_beta_files),'smooth_fwhm_mm',[0 0 0], ...
    't1_sha256',H('sha256',cfg.t1),'tpm_sha256',H('sha256',cfg.tpm));
H('json',fullfile(cfg.output_dir,'trial_beta_files.json'),all_beta_files);
H('json',fullfile(cfg.output_dir,'all_response_records.json'),all_response_records);
H('json',fullfile(cfg.output_dir,'preprocessing_result.json'),result);
save(fullfile(cfg.output_dir,'preprocessing_result.mat'),'result','cfg','runtime','-v7.3');
end

function varargout=H(action,varargin)
% Short dispatcher keeps testable numerical helpers independent of SPM.
[varargout{1:nargout}]=bratop_spm_helpers(action,varargin{:});
end
