function varargout=bratop_spm_helpers(action,varargin)
% Configuration, nuisance-regression, and file utilities.
switch action
    case 'normalize', varargout{1}=normalize_config(varargin{:});
    case 'validate', validate_config(varargin{:});
    case 'participant', varargout{1}=participant(varargin{:});
    case 'events', varargout{1}=events_retained(varargin{:});
    case 'condition', varargout{1}=condition(varargin{:});
    case 'motion', [varargout{1:nargout}]=motion_nuisance(varargin{:});
    case 'reslice', varargout{1}=reslice(varargin{:});
    case 'write_mask', write_mask(varargin{:});
    case 'tissue_means', varargout{1}=tissue_means(varargin{:});
    case 'counts', varargout{1}=counts(varargin{:});
    case 'copy_nifti', varargout{1}=copy_nifti(varargin{:});
    case 'run', run_batch(varargin{:});
    case 'json', write_json(varargin{:});
    case 'sha256', varargout{1}=sha256(varargin{:});
    otherwise, error('BraTop:Action','Unknown helper action');
end
end

function cfg=normalize_config(cfg)
if ~isfield(cfg,'runs'), return; end
for r=1:numel(cfg.runs)
    run=cfg.runs(r);
    if isfield(run,'acquisition_phase') && ~isempty(run.acquisition_phase)
        if isfield(run,'run_role') && ~isempty(run.run_role)
            assert(strcmp(run.run_role,run.acquisition_phase),'BraTop:Phase','Conflicting run role/phase');
        end
        cfg.runs(r).run_role=run.acquisition_phase;
    elseif isfield(run,'run_role') && ~isempty(run.run_role)
        cfg.runs(r).acquisition_phase=run.run_role;
    end
end
end

function validate_config(cfg)
required={'protocol_id','output_dir','t1','t1_image_kind','tpm', ...
    'visual_roi','runs','discard_scans','tr','n_slices','slice_order','reference_slice', ...
    'acquisition_time_seconds','microtime_resolution','microtime_onset','mni_voxel_mm', ...
    'mni_bounding_box','smooth_fwhm_mm','motion_qc','acquisition_condition'};
for i=1:numel(required)
    assert(isfield(cfg,required{i}) && ~isempty(cfg.(required{i})), ...
        'BraTop:MissingConfiguration','Required configuration missing: %s',required{i});
end
assert(isfile(cfg.t1) && isfile(cfg.tpm),'BraTop:InputFile','Missing T1 or TPM');
assert(any(strcmp(cfg.t1_image_kind,{'T1w','MP2RAGE_UNI','MP2RAGE_T1_suitable_for_segmentation'})), ...
    'BraTop:T1Kind','INV1/INV2 standalone magnitude images are not accepted as T1');
assert(cfg.tr==2 && cfg.discard_scans==5 && cfg.n_slices==48);
assert(isequal(cfg.slice_order(:)',1:48) && cfg.reference_slice==25);
assert(abs(cfg.acquisition_time_seconds-(2-2/48))<1e-12);
assert(cfg.microtime_resolution==48 && cfg.microtime_onset==25);
assert(isequal(cfg.mni_voxel_mm(:)',[3 3 3]));
assert(isequal(cfg.mni_bounding_box,[-78 -112 -70;78 76 85]));
assert(isequal(cfg.smooth_fwhm_mm(:)',[0 0 0]),'BraTop:Smoothing','Main decoding has no smoothing');
assert(strcmp(cfg.acquisition_condition,'single_band_48_uniform_ascending'));
assert(strcmp(cfg.glm_method,'LS-S') && cfg.highpass_seconds==128 ...
    && isequal(cfg.hrf_derivatives(:)',[0 0]) && strcmp(cfg.residual_covariance,'AR(1)'));
assert(cfg.motion_qc.fd_threshold_mm==0.5 && cfg.motion_qc.mean_fd_threshold_mm==0.3);
assert(cfg.motion_qc.flagged_fraction_threshold==0.20 && cfg.motion_qc.head_radius_mm==50);
roi=cfg.visual_roi;
assert(isfield(roi,'mask') && ~isempty(roi.mask) && isfile(roi.mask),'BraTop:ROI','Missing visual ROI mask');
assert(strcmp(roi.space,'MNI') && ~isempty(roi.atlas_name) && ~isempty(roi.atlas_version) ...
    && ~isempty(roi.label_values) && all(isfinite(roi.label_values)) ...
    && all(roi.label_values>0) && all(roi.label_values==floor(roi.label_values)),'BraTop:ROIProvenance', ...
    'Provide MNI ROI atlas/version and positive labels; binary mask uses [1]');
assert(~isempty(cfg.runs),'BraTop:Runs','No real run records supplied');
participants=cell(numel(cfg.runs),1); run_ids=cell(numel(cfg.runs),1);
for r=1:numel(cfg.runs)
    run=cfg.runs(r); participants{r}=participant(run); run_ids{r}=char(string(run.run_id));
    assert(isfield(run,'bold') && ~isempty(run.bold) && isfile(run.bold),'BraTop:BOLD','Missing raw BOLD');
    assert(any(strcmp(run.run_role,{'original','independent_test'})),'BraTop:RunRole','Use original or independent_test');
    assert(strcmp(run.task_type,'single'),'BraTop:Task','Paired-object responses are a separate behavioral protocol');
    assert(isfield(run,'acquisition_verified') && isequal(run.acquisition_verified,true), ...
        'BraTop:AcquisitionUnverified','Verify real single-band 48-slice uniform ascending acquisition');
    assert(isfield(run,'slice_timing_metadata_ms') && numel(run.slice_timing_metadata_ms)==48 ...
        && max(abs(run.slice_timing_metadata_ms(:)'-(0:47)*(2000/48)))<1e-3, ...
        'BraTop:SliceMetadata','Recorded slice timings do not match this conditional protocol');
    assert(isfield(run,'acquisition_metadata_file') && ~isempty(run.acquisition_metadata_file) ...
        && isfile(run.acquisition_metadata_file),'BraTop:Metadata','Keep actual acquisition metadata');
    assert(any(strcmp(run.onset_origin,{'original_scan_zero','retained_scan_zero'})), ...
        'BraTop:OnsetOrigin','Declare the log time origin explicitly');
    assert(~isempty(run.events) && isfield(run,'events_source_file') && ~isempty(run.events_source_file) ...
        && isfile(run.events_source_file),'BraTop:Events','Keep actual presentation log and explicit events');
end
assert(numel(unique(participants))==1,'BraTop:Subject','One config must use one subject/T1');
assert(numel(unique(run_ids))==numel(run_ids),'BraTop:RunIDs','Run IDs must be unique');
end

function value=participant(run)
if isfield(run,'participant_id') && ~isempty(run.participant_id)
    value=char(string(run.participant_id));
elseif isfield(run,'subject_id') && ~isempty(run.subject_id)
    value=char(string(run.subject_id));
else, error('BraTop:Subject','Missing participant_id');
end
end

function events=events_retained(run,cfg,n_scans)
events=run.events; ids=cell(numel(events),1);
for e=1:numel(events)
    event=events(e); ids{e}=char(string(event.trial_id));
    assert(isfield(event,'onset_seconds') && isfinite(event.onset_seconds));
    assert(isfield(event,'duration_seconds') && event.duration_seconds==6, ...
        'BraTop:Duration','This protocol specifies six-second stimuli');
    assert(isfield(event,'response_partition') && ~isempty(event.response_partition));
    assert(isfield(event,'image_partition') && ~isempty(event.image_partition));
    assert(isfield(event,'image_id') && ~isempty(event.image_id));
    assert(isfield(event,'category_id') && ~isempty(event.category_id) ...
        && isfield(event,'structure_id') && ~isempty(event.structure_id));
    if strcmp(run.run_role,'independent_test')
        assert(any(strcmp(event.response_partition,{'seen_test','unseen_test'})), ...
            'BraTop:TestRun','Independent test run cannot contain train/validation responses');
    else
        assert(any(strcmp(event.response_partition,{'train','val','aux_unseen_test'})), ...
            'BraTop:OriginalRun','Original unseen responses must be auxiliary, not main test');
    end
    if strcmp(event.response_partition,'seen_test'), expected_image='train';
    elseif any(strcmp(event.response_partition,{'unseen_test','aux_unseen_test'})), expected_image='unseen_test';
    else, expected_image=event.response_partition;
    end
    assert(strcmp(event.image_partition,expected_image),'BraTop:ImagePartition','Response/image partition mismatch');
    shift=0;
    if strcmp(run.onset_origin,'original_scan_zero'), shift=cfg.discard_scans*cfg.tr; end
    onset=event.onset_seconds-shift;
    assert(onset>=0 && onset+event.duration_seconds<=n_scans*cfg.tr, ...
        'BraTop:Onset','Event falls outside retained time series');
    events(e).onset_retained_seconds=onset;
    events(e).onset_origin=run.onset_origin; events(e).onset_shift_seconds=shift;
end
assert(numel(unique(ids))==numel(ids),'BraTop:TrialIDs','Duplicate trial ID within one run');
end

function c=condition(name,onsets,durations)
c=struct('name',name,'onset',onsets,'duration',durations,'tmod',0, ...
    'pmod',struct('name',{},'param',{},'poly',{}),'orth',0);
end

function [motion24,fd,spikes,qc]=motion_nuisance(motion,rules)
% Translation mm, rotation radians. Reset the difference at each run boundary.
assert(size(motion,2)==6 && all(isfinite(motion(:))));
delta=[zeros(1,6);diff(motion,1,1)];
motion24=[motion delta motion.^2 delta.^2];
fd=sum(abs(delta(:,1:3)),2)+rules.head_radius_mm*sum(abs(delta(:,4:6)),2); fd(1)=0;
flagged=fd>rules.fd_threshold_mm;
mean_fd=mean(fd); fraction=mean(flagged);
mean_failed=mean_fd>rules.mean_fd_threshold_mm;
fraction_failed=fraction>rules.flagged_fraction_threshold;
spikes=zeros(size(motion,1),nnz(flagged)); which=find(flagged);
for k=1:numel(which), spikes(which(k),k)=1; end
qc=struct('fd_mm',fd','mean_fd_mm',mean_fd,'flagged_fraction',fraction, ...
    'n_flagged',nnz(flagged),'flagged_retained_indices_zero_based',(which-1)', ...
    'excluded',mean_failed||fraction_failed,'mean_fd_exclusion',mean_failed, ...
    'flagged_fraction_exclusion',fraction_failed,'rules',rules, ...
    'flag_neighborhood_expansion',0,'time_series_rows_deleted',false);
end

function output=reslice(source,reference,interpolation,folder,label)
% Grid-only resampling in an explicitly shared MNI space; no transform fit.
clear matlabbatch;
matlabbatch{1}.spm.spatial.coreg.write.ref={reference};
matlabbatch{1}.spm.spatial.coreg.write.source={source};
matlabbatch{1}.spm.spatial.coreg.write.roptions=struct( ...
    'interp',interpolation,'wrap',[0 0 0],'mask',0,'prefix','resliced_');
run_batch(matlabbatch,folder,label); output=spm_file(source,'prefix','resliced_');
vs=spm_vol(output); vr=spm_vol(reference);
assert(isequal(vs.dim,vr.dim) && max(abs(vs.mat(:)-vr.mat(:)))<1e-5, ...
    'BraTop:MaskGrid','Functional and mask grids differ after resampling');
end

function write_mask(header,mask,path)
header.fname=path; header.dt=[2 0]; header.n=[1 1]; header.pinfo=[1;0;0];
spm_write_vol(header,double(mask));
end

function signals=tissue_means(scans,wm,csf,grid)
signals=zeros(numel(scans),2);
for t=1:numel(scans)
    v=spm_vol(scans{t});
    assert(isequal(v.dim,grid.dim) && max(abs(v.mat(:)-grid.mat(:)))<1e-5);
    data=spm_read_vols(v); w=data(wm); c=data(csf);
    assert(all(isfinite(w)) && all(isfinite(c)),'BraTop:TissueSignal','Invalid WM/CSF signal');
    signals(t,:)=[mean(w),mean(c)];
end
end

function result=counts(values)
names=unique(values); result=struct();
for k=1:numel(names), result.(matlab.lang.makeValidName(names{k}))=sum(strcmp(values,names{k})); end
end

function output=copy_nifti(input,folder,name)
if ~isfolder(folder), mkdir(folder); end
output=fullfile(folder,name);
assert(~isfile(output),'BraTop:CopyTarget','Copy target already exists');
if endsWith(input,'.gz')
    temp=gunzip(input,folder);
    if ~strcmp(temp{1},output), movefile(temp{1},output); end
else, copyfile(input,output);
end
end

function run_batch(matlabbatch,folder,name)
save(fullfile(folder,[name '.mat']),'matlabbatch'); spm_jobman('run',matlabbatch);
end

function write_json(path,value)
fid=fopen(path,'w','n','UTF-8'); assert(fid~=-1,'BraTop:Write','Cannot write %s',path);
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
fwrite(fid,unicode2native(jsonencode(value),'UTF-8'),'uint8');
end

function hex=sha256(path)
fid=fopen(path,'rb'); assert(fid~=-1,'BraTop:Hash','Cannot hash input');
cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
md=java.security.MessageDigest.getInstance('SHA-256');
while ~feof(fid)
    bytes=fread(fid,1024*1024,'*uint8'); if ~isempty(bytes), md.update(typecast(bytes,'int8')); end
end
value=typecast(md.digest(),'uint8'); hex=lower(reshape(dec2hex(value,2)',1,[]));
end
