"""Đánh giá migration chỉ đọc; không tạo run mới hoặc sửa identity cũ."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from . import pipeline as p
from .full_generation import plan,validate_row,stable_e0_identity
from .inputs import tree_files
from .placement import FALLBACK_V2_POLICY,POLICY,validate_record


def validate_sampling_metadata(row,statistic,keys,position,cfg):
    """Xác minh số lần thử theo policy fallback đã ghi trong journal."""
    fallback=statistic.get('placement_fallback',{})
    is_v2=fallback.get('policy')==FALLBACK_V2_POLICY
    expected_attempts=cfg['max_attempts'] if is_v2 else row['attempt']+1
    if (statistic['class_id']!=row['class_id'] or statistic['index']!=keys[position][1]
        or statistic['attempts']!=expected_attempts or statistic['accepted'] is not True
        or statistic['target_bin']!=row['overlap_bin']
        or sum(statistic['rejected'].values())!=statistic['attempts']-1):
        raise ValueError('Migration sampling metadata differs')
    validate_record(row,statistic,cfg)


def assess(source,hash_index,expected_index_sha256,sources,cfg,target_identity):
    """Khóa index ngoài run, kiểm bytes + identity + replay prefix; không bypass resume."""
    source=Path(source);hash_index=Path(hash_index)
    if p.file_hash(hash_index)!=expected_index_sha256:raise ValueError('Migration checksum index pin mismatch')
    expected=json.loads(hash_index.read_text());files=tree_files(source)
    actual={name:path for name,path in files.items() if name!='.run.lock'}
    if set(actual)!=set(expected):raise ValueError('Migration file coverage mismatch')
    for name,path in actual.items():
        if p.file_hash(path)!=expected[name]:raise ValueError('Migration payload hash changed: '+name)
    old=json.loads((source/'run_identity.json').read_text())
    if old['schema']!='e1-generation-journal-v1':raise ValueError('Unknown journal schema')
    original_identity=old['identity']
    def inputs(identity):
        value={k:v for k,v in identity.items() if k!='source_sha256'}
        if 'E0' in value:value['E0']=stable_e0_identity(value['E0'])
        return value
    if inputs(original_identity)!=inputs(target_identity):
        raise ValueError('Migration inputs/config/runtime/encoder differ')
    old_code=original_identity['source_sha256'];new_code=target_identity['source_sha256']
    root=Path(__file__).resolve().parents[2]
    live=list((root/'experiments/e1').glob('*.py'))+list((root/'src/overlap_digits').rglob('*.py'))
    if {f.relative_to(root).as_posix():p.file_hash(f) for f in live}!=new_code:
        raise ValueError('Target source identity does not match current checkout')
    allowed_modified={'experiments/e1/pipeline.py','experiments/e1/placement.py','experiments/e1/migration_review.py','experiments/e1/full_generation.py','experiments/e1/migrate.py'}
    allowed_added={'experiments/e1/dry_run.py'}
    if not set(old_code)<=set(new_code):raise ValueError('Source deletion not permitted')
    added=set(new_code)-set(old_code)
    modified={name for name in set(old_code)&set(new_code) if old_code[name]!=new_code[name]}
    changes=added|modified
    if not changes or not added<=allowed_added or not modified<=allowed_modified:
        raise ValueError('Unexpected migration source changes')
    if p.digest(p.canonical_json(cfg))!=original_identity['config_sha256']:raise ValueError('Config identity mismatch')
    if (source/'config.json').read_bytes()!=p.canonical_json(cfg):raise ValueError('Stored config differs')
    keys=list(plan(cfg,old['divisor']))
    if old['requested']!=len(keys):raise ValueError('Migration quota mismatch')
    audit=p.audit_sources(list(sources.values()))
    allowed_sources={s.id for s in sources.values() if s.split=='train'}-set(audit['excluded_train_ids'])
    seen=set();cursor=0
    with closing(sqlite3.connect((source.resolve()/'journal.sqlite3').as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Migration journal corrupt')
        for pos,sid,record,stat,pixel in db.execute('SELECT * FROM samples ORDER BY position'):
            if pos!=cursor or pos>=len(keys):raise ValueError('Migration journal gap/extra')
            row=json.loads(record);statistic=json.loads(stat)
            if sid!=row['sample_id'] or sid in seen:raise ValueError('Migration duplicate/incorrect ID')
            validate_sampling_metadata(row,statistic,keys,pos,cfg)
            image=validate_row(row,pos,keys,sources,allowed_sources,cfg,(source/row['image_path']).read_bytes())
            if p.digest(image.tobytes())!=pixel:raise ValueError('Migration pixel hash differs')
            seen.add(sid);cursor+=1
    if len([n for n in files if n.startswith('images/')])!=cursor:raise ValueError('Migration image/journal coverage')
    # Không sửa run_identity, không gọi writer, không sao chép/di chuyển prefix.
    return {'status':'VERIFIED_FOR_MIGRATION_REVIEW_ONLY','prefix_replayed':cursor,
            'payload_files_verified':len(expected),'requested':len(keys),'source_changes':sorted(changes),
            'old_run_identity_sha256':p.file_hash(source/'run_identity.json'),
            'old_checksum_index_sha256':expected_index_sha256,
            'target_identity_sha256':p.digest(p.canonical_json(target_identity)),
            'legacy_E0_timing_keys_not_used_for_identity':sorted(set(original_identity.get('E0',{}))&{'listing_seconds','hash_seconds','total_seconds'}),
            'proposed_policy':POLICY,'resume_performed':False,'migration_applied':False,
            'requirement':'Separate approved new-run migration with immutable old run and old/new provenance; do not edit old identity'}
