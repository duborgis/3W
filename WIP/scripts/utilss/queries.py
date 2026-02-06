MEDIA_NAN_PCT_PER_WELL = """
SELECT 
    well_id, 
    AVG(aber_ckgl) AS avg_aber_ckgl, 
    AVG(aber_ckp) AS avg_aber_ckp, 
    AVG(estado_dhsv) AS avg_estado_dhsv, -- Se forem numéricas (0/1)
    AVG(estado_m1) AS avg_estado_m1, 
    AVG(estado_m2) AS avg_estado_m2, 
    AVG(estado_pxo) AS avg_estado_pxo, 
    AVG(estado_sdv_gl) AS avg_estado_sdv_gl, 
    AVG(estado_sdv_p) AS avg_estado_sdv_p, 
    AVG(estado_w1) AS avg_estado_w1, 
    AVG(estado_w2) AS avg_estado_w2, 
    AVG(estado_xo) AS avg_estado_xo, 
    AVG(p_anular) AS avg_p_anular, 
    AVG(p_jus_bs) AS avg_p_jus_bs, 
    AVG(p_jus_ckgl) AS avg_p_jus_ckgl, 
    AVG(p_jus_ckp) AS avg_p_jus_ckp, 
    AVG(p_mon_ckgl) AS avg_p_mon_ckgl, 
    AVG(p_mon_ckp) AS avg_p_mon_ckp, 
    AVG(p_mon_sdv_p) AS avg_p_mon_sdv_p, 
    AVG(p_pdg) AS avg_p_pdg, 
    AVG(pt_p) AS avg_pt_p, 
    AVG(p_tpt) AS avg_p_tpt, 
    AVG(qbs) AS avg_qbs, 
    AVG(qgl) AS avg_qgl, 
    AVG(t_jus_ckp) AS avg_t_jus_ckp, 
    AVG(t_mon_ckp) AS avg_t_mon_ckp, 
    AVG(t_pdg) AS avg_t_pdg, 
    AVG(t_tpt) AS avg_t_tpt,
    AVG(state) AS avg_state
FROM public.null_percentage_analysis_full
GROUP BY well_id;
"""

MEDIA_NAN_PCT_PER_EVENT = """
SELECT 
    event_id, 
    AVG(aber_ckgl) AS avg_aber_ckgl, 
    AVG(aber_ckp) AS avg_aber_ckp, 
    AVG(estado_dhsv) AS avg_estado_dhsv, -- Se forem numéricas (0/1)
    AVG(estado_m1) AS avg_estado_m1, 
    AVG(estado_m2) AS avg_estado_m2, 
    AVG(estado_pxo) AS avg_estado_pxo, 
    AVG(estado_sdv_gl) AS avg_estado_sdv_gl, 
    AVG(estado_sdv_p) AS avg_estado_sdv_p, 
    AVG(estado_w1) AS avg_estado_w1, 
    AVG(estado_w2) AS avg_estado_w2, 
    AVG(estado_xo) AS avg_estado_xo, 
    AVG(p_anular) AS avg_p_anular, 
    AVG(p_jus_bs) AS avg_p_jus_bs, 
    AVG(p_jus_ckgl) AS avg_p_jus_ckgl, 
    AVG(p_jus_ckp) AS avg_p_jus_ckp, 
    AVG(p_mon_ckgl) AS avg_p_mon_ckgl, 
    AVG(p_mon_ckp) AS avg_p_mon_ckp, 
    AVG(p_mon_sdv_p) AS avg_p_mon_sdv_p, 
    AVG(p_pdg) AS avg_p_pdg, 
    AVG(pt_p) AS avg_pt_p, 
    AVG(p_tpt) AS avg_p_tpt, 
    AVG(qbs) AS avg_qbs, 
    AVG(qgl) AS avg_qgl, 
    AVG(t_jus_ckp) AS avg_t_jus_ckp, 
    AVG(t_mon_ckp) AS avg_t_mon_ckp, 
    AVG(t_pdg) AS avg_t_pdg, 
    AVG(t_tpt) AS avg_t_tpt,
    AVG(state) AS avg_state
FROM public.null_percentage_analysis_full
GROUP BY event_id;
"""

MEDIA_NAN_PCT_PER_INSTANCE= """
SELECT 
    instance, 
    AVG(aber_ckgl) AS avg_aber_ckgl, 
    AVG(aber_ckp) AS avg_aber_ckp, 
    AVG(estado_dhsv) AS avg_estado_dhsv, -- Se forem numéricas (0/1)
    AVG(estado_m1) AS avg_estado_m1, 
    AVG(estado_m2) AS avg_estado_m2, 
    AVG(estado_pxo) AS avg_estado_pxo, 
    AVG(estado_sdv_gl) AS avg_estado_sdv_gl, 
    AVG(estado_sdv_p) AS avg_estado_sdv_p, 
    AVG(estado_w1) AS avg_estado_w1, 
    AVG(estado_w2) AS avg_estado_w2, 
    AVG(estado_xo) AS avg_estado_xo, 
    AVG(p_anular) AS avg_p_anular, 
    AVG(p_jus_bs) AS avg_p_jus_bs, 
    AVG(p_jus_ckgl) AS avg_p_jus_ckgl, 
    AVG(p_jus_ckp) AS avg_p_jus_ckp, 
    AVG(p_mon_ckgl) AS avg_p_mon_ckgl, 
    AVG(p_mon_ckp) AS avg_p_mon_ckp, 
    AVG(p_mon_sdv_p) AS avg_p_mon_sdv_p, 
    AVG(p_pdg) AS avg_p_pdg, 
    AVG(pt_p) AS avg_pt_p, 
    AVG(p_tpt) AS avg_p_tpt, 
    AVG(qbs) AS avg_qbs, 
    AVG(qgl) AS avg_qgl, 
    AVG(t_jus_ckp) AS avg_t_jus_ckp, 
    AVG(t_mon_ckp) AS avg_t_mon_ckp, 
    AVG(t_pdg) AS avg_t_pdg, 
    AVG(t_tpt) AS avg_t_tpt,
    AVG(state) AS avg_state
FROM public.null_percentage_analysis_full
GROUP BY instance;
"""



MEDIA_NAN_PCT_PER_EVENT_RESTRITO = """
SELECT 
    event_id, 
    AVG(p_anular) AS avg_p_anular, 
    AVG(p_jus_ckgl) AS avg_p_jus_ckgl, 
    AVG(p_jus_ckp) AS avg_p_jus_ckp, 
    AVG(p_mon_ckp) AS avg_p_mon_ckp, 
    AVG(p_pdg) AS avg_p_pdg, 
    AVG(p_tpt) AS avg_p_tpt, 
    AVG(qgl) AS avg_qgl, 
    AVG(t_jus_ckp) AS avg_t_jus_ckp, 
    AVG(t_mon_ckp) AS avg_t_mon_ckp, 
    AVG(t_pdg) AS avg_t_pdg, 
    AVG(t_tpt) AS avg_t_tpt,
    AVG(state) AS avg_state
FROM public.null_percentage_analysis_full
GROUP BY event_id;
"""


QUERY_NULL_QUE_SE_REPETEM = """
WITH null_vars AS (
    SELECT 
        well_id,
        event_id,
        instance,
        ARRAY_AGG(column_name) as null_columns
    FROM (
        SELECT 
            well_id,
            event_id,
            instance,
            jsonb_object_keys(to_jsonb(null_percentage_analysis) - 'event_id' - 'well_id' - 'instance') as column_name,
            jsonb_each_text(to_jsonb(null_percentage_analysis) - 'event_id' - 'well_id' - 'instance')::text
        FROM null_percentage_analysis
    ) subq
    WHERE column_name NOT IN ('event_id', 'well_id', 'instance')
    GROUP BY well_id, event_id, instance
)
SELECT 
    well_id,
    COUNT(DISTINCT event_id) as num_eventos,
    COUNT(*) as num_instancias,
    ARRAY_AGG(DISTINCT event_id ORDER BY event_id) as eventos
FROM null_vars
GROUP BY well_id
ORDER BY num_instancias DESC;
"""


QUERY_POCOS_POR_EVENTO = """
SELECT 
    event_id,
    COUNT(DISTINCT well_id) as num_pocos,
    COUNT(*) as num_instancias,
    ARRAY_AGG(DISTINCT well_id ORDER BY well_id) as pocos
FROM null_percentage_analysis
GROUP BY event_id
ORDER BY event_id;
"""

QUERY_POCOS_X_EVENTOS = """
SELECT * FROM pocos_x_eventos_v2;
"""