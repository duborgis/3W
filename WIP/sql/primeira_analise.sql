-- SELECT event_id, well_id, aber_ckgl, aber_ckp, estado_dhsv, estado_m1, estado_m2, 
--     estado_pxo, estado_sdv_gl, estado_sdv_p, estado_w1, estado_w2, 
--     estado_xo, p_anular, p_jus_bs, p_jus_ckgl, p_jus_ckp, 
--     p_mon_ckgl, p_mon_ckp, p_mon_sdv_p, p_pdg, pt_p, p_tpt, 
--     qbs, qgl, t_jus_ckp, t_mon_ckp, t_pdg, t_tpt, state, class 
-- FROM public.null_percentage_analysis_full
-- LIMIT 100

-- SELECT * 
-- FROM public.null_percentage_analysis_full
-- LIMIT 100


-- SELECT well_id, aber_ckgl, aber_ckp, estado_dhsv, estado_m1, estado_m2, 
--     estado_pxo, estado_sdv_gl, estado_sdv_p, estado_w1, estado_w2, 
--     estado_xo, p_anular, p_jus_bs, p_jus_ckgl, p_jus_ckp, 
--     p_mon_ckgl, p_mon_ckp, p_mon_sdv_p, p_pdg, pt_p, p_tpt, 
--     qbs, qgl, t_jus_ckp, t_mon_ckp, t_pdg, t_tpt, state, class 
-- FROM public.null_percentage_analysis_full
-- GROUP BY well_id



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