-- CoralSpotter contributions on Supabase. Run once in the Supabase SQL editor (or `supabase db push`).
-- Access model: only the server (service-role key in the Vercel function) touches these objects.
-- Row Level Security is ON with no policies, so the public anon key can read or write nothing.

create table if not exists public.contributions (
  id                  text primary key,
  created_at          timestamptz not null default now(),
  updated_at          timestamptz not null default now(),
  contributor_id      text not null,
  pixel_sha256        text not null unique,
  width               integer not null,
  height              integer not null,
  label_width         integer not null,
  label_height        integer not null,
  model_version       text,
  model_sha256        text,
  runtime             text,
  coral_cover         double precision,
  mean_confidence     double precision,
  status              text not null default 'unreviewed' check (status in ('unreviewed', 'accepted', 'rejected')),
  rating              text check (rating in ('correct', 'partly', 'wrong')),
  wrong_category_ids  jsonb not null default '[]'::jsonb,
  notes               text check (char_length(notes) <= 2000),
  site                text check (char_length(site) <= 200),
  depth_m             double precision check (depth_m between 0 and 200),
  captured_on         text check (char_length(captured_on) <= 32),
  times_submitted     integer not null default 1,
  label_source        text not null default 'model_pseudo_label' check (label_source in ('model_pseudo_label', 'human_corrected')),
  corrected_at        timestamptz,
  reviewed_by         text,
  reviewed_at         timestamptz
);
create index if not exists contributions_created_idx on public.contributions (created_at desc);
create index if not exists contributions_status_idx on public.contributions (status);
create index if not exists contributions_contributor_day_idx on public.contributions (contributor_id, created_at);
alter table public.contributions enable row level security;

-- Aggregates for the Dataset page.
create or replace function public.contribution_stats()
returns json language sql stable security definer set search_path = public as $$
  select json_build_object(
    'schema_version', 1,
    'total', count(*),
    'by_status', json_build_object(
      'unreviewed', count(*) filter (where status = 'unreviewed'),
      'accepted',   count(*) filter (where status = 'accepted'),
      'rejected',   count(*) filter (where status = 'rejected')),
    'by_rating', json_build_object(
      'correct', count(*) filter (where rating = 'correct'),
      'partly',  count(*) filter (where rating = 'partly'),
      'wrong',   count(*) filter (where rating = 'wrong')),
    'by_label_source', json_build_object(
      'model_pseudo_label', count(*) filter (where label_source = 'model_pseudo_label'),
      'human_corrected',    count(*) filter (where label_source = 'human_corrected')),
    'with_feedback', count(*) filter (where rating is not null),
    'mean_coral_cover', avg(coral_cover),
    'submissions', coalesce(sum(times_submitted), 0),
    'daily', coalesce((select json_agg(d order by d.day) from (
        select to_char(created_at at time zone 'utc', 'YYYY-MM-DD') as day, count(*) as count
        from public.contributions group by 1) d), '[]'::json),
    'label_source', 'model pseudo-labels unless corrected by a person (human_corrected)')
  from public.contributions;
$$;

-- Daily per-user quota check (UTC day).
create or replace function public.contributions_today(user_id text)
returns integer language sql stable security definer set search_path = public as $$
  select count(*)::integer from public.contributions
  where contributor_id = user_id and created_at >= date_trunc('day', now() at time zone 'utc') at time zone 'utc';
$$;

revoke all on function public.contribution_stats() from public, anon, authenticated;
revoke all on function public.contributions_today(text) from public, anon, authenticated;
grant execute on function public.contribution_stats() to service_role;
grant execute on function public.contributions_today(text) to service_role;

-- Private bucket for photos, label maps, overlays and thumbnails (served only through signed URLs).
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('contributions', 'contributions', false, 10485760, array['image/jpeg', 'image/png'])
on conflict (id) do nothing;
