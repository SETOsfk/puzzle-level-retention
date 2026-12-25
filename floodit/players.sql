-- One row per new player (first event within an hour of first touch). BigQuery, standard SQL. Days are 24-hour blocks.
WITH e AS (
  SELECT user_pseudo_id id, event_name n, event_timestamp ts, user_first_touch_timestamp ft,
    DIV(event_timestamp-user_first_touch_timestamp, 86400000000) d, platform pf, geo.continent ct, geo.country co,
    device.category dc, traffic_source.medium md,
    (SELECT value.string_value FROM UNNEST(event_params) WHERE key='board') bd,
    (SELECT value.int_value FROM UNNEST(event_params) WHERE key='engagement_time_msec') ms,
    (SELECT COALESCE(value.string_value, CAST(value.int_value AS STRING)) FROM UNNEST(user_properties) WHERE key='initial_extra_steps') ies,
    (SELECT COALESCE(value.string_value, CAST(value.int_value AS STRING)) FROM UNNEST(user_properties) WHERE key='ad_frequency') adf
  FROM `firebase-public-project.analytics_153293282.events_*`
  WHERE user_first_touch_timestamp>=UNIX_MICROS(TIMESTAMP '2018-06-12')),
g AS (SELECT id, d, COUNTIF(n IN ('level_start','level_start_quickplay')) c, MAX(IF(n='user_engagement',1,0)) a
  FROM e WHERE d BETWEEN 0 AND 27 GROUP BY 1,2),
h AS (SELECT id, STRING_AGG(CONCAT(d,':',c,':',a),' ' ORDER BY d) days FROM g GROUP BY id)
SELECT ANY_VALUE(pf) platform, DIV(MIN(ft)-UNIX_MICROS(TIMESTAMP '2018-06-12'),3600000000) hour0, ANY_VALUE(ct) continent,
  MAX(IF(co='United States',1,0)) us, ANY_VALUE(dc) device, MAX(IF(md='organic',1,0)) organic, MIN(ies) steps, MIN(adf) ads,
  COUNTIF(d=0) events, DIV(SUM(IF(d=0,ms,0)),1000) seconds, COUNTIF(d=0 AND n='session_start') sessions,
  COUNTIF(d=0 AND n='level_start_quickplay') q_start, COUNTIF(d=0 AND n='level_complete_quickplay') q_win,
  COUNTIF(d=0 AND n='level_fail_quickplay') q_fail, COUNTIF(d=0 AND n='level_reset_quickplay') q_reset,
  COUNTIF(d=0 AND n='level_start') p_start, COUNTIF(d=0 AND n='level_complete') p_win, COUNTIF(d=0 AND n='level_fail') p_fail,
  COUNTIF(d=0 AND n IN ('level_retry','level_retry_quickplay')) retry,
  COUNTIF(d=0 AND n='level_start_quickplay' AND bd='S') small, COUNTIF(d=0 AND n='level_start_quickplay' AND bd='L') large,
  COUNTIF(d=0 AND n='use_extra_steps') extra, COUNTIF(d=0 AND n='no_more_extra_steps') no_more,
  COUNTIF(d=0 AND n='ad_reward') reward, COUNTIF(d=0 AND n='screen_view') screens, COUNTIF(d=0 AND n='app_exception') crashes,
  DIV(MAX(IF(d=0,ts-ft,0)),60000000) last_min, MIN(IF(n='app_remove',d,NULL)) removed_day,
  COUNTIF(n='in_app_purchase') purchases, ANY_VALUE(days) days
FROM e JOIN h USING(id) GROUP BY id HAVING MIN(ts)-MIN(ft)<=3600000000 ORDER BY hour0
