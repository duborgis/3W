SELECT * FROM public.null_percentage_analysis
WHERE event_id = '5';

SELECT * FROM public.null_percentage_analysis
WHERE event_id = '5'
AND GREATEST(
    aber_ckgl, aber_ckp, estado_dhsv, estado_m1, estado_m2, 
    estado_pxo, estado_sdv_gl, estado_sdv_p, estado_w1, estado_w2, 
    estado_xo, p_anular, p_jus_bs, p_jus_ckgl, p_jus_ckp, 
    p_mon_ckgl, p_mon_ckp, p_mon_sdv_p, p_pdg, pt_p, p_tpt, 
    qbs, qgl, t_jus_ckp, t_mon_ckp, t_pdg, t_tpt, state, class
) < 100
AND well_id <> 'SIMULATED';


SELECT * FROM public.query_pocos_por_evento
LIMIT 100;

SELECT * FROM public.query_null_repetem
LIMIT 100;

SELECT * FROM public.query_consistencia_variaveis
LIMIT 100;

SELECT * FROM public.query_variaveis_confiaveis
WHERE event_id = '5'
LIMIT 100;