import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import yaml
from src.datos import leer_y_preparar, CLASES
from src.modelos import entrenar
from src.figuras import generar_figuras

ROOT=Path(__file__).resolve().parent


def config():
    return yaml.safe_load((ROOT/'configuracion.yaml').read_text(encoding='utf-8'))


def inspeccionar(cfg):
    raw=ROOT/cfg['datos']['origen']
    full, limpio, audit=leer_y_preparar(raw,cfg['datos']['variables'],cfg['datos']['elegibilidad'])
    sha=hashlib.sha256(raw.read_bytes()).hexdigest()
    audit['sha256_original']=sha
    d=ROOT/'resultados'; (d/'metricas').mkdir(parents=True,exist_ok=True)
    (d/'procesados').mkdir(parents=True,exist_ok=True)
    full.to_csv(d/'procesados'/'auditoria_253.csv',index=False)
    limpio.to_csv(d/'procesados'/'muestra_modelado.csv',index=False)
    (d/'metricas'/'auditoria.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    grupos=limpio[limpio.huella.isin(limpio.groupby('huella').falla.nunique().loc[lambda x:x>1].index)]
    grupos[['id_peer','especimen','huella','falla']].to_csv(d/'metricas'/'casos_ambiguos.csv',index=False)
    print(f"PEER: {len(full)} originales, {len(limpio)} elegibles, {audit['excluidos']} excluidos")
    print('Fallas:',audit['recuento_clases'])
    print('Grupos con entradas iguales y etiquetas distintas:',audit['grupos_huella_ambiguos'])
    return limpio


def tex_tablas(run):
    out=ROOT/'resultados'/'tablas';out.mkdir(parents=True,exist_ok=True)
    lb=run['lb']; m=run['meta']; test=pd.read_csv(ROOT/'resultados'/'metricas'/'prueba_modelo_seleccionado.csv').iloc[0]
    etiquetas={'dummy':'Base mayoritaria','decision_tree':'Decision Tree',
              'random_forest':'Random Forest','xgboost':'XGBoost','mlp':'MLP'}
    b=[r'\begin{tabular}{lrrr}',r'\toprule',r'Modelo & $F_1$ macro CV & DE & MCC OOF \\',r'\midrule']
    for _,r in lb.iterrows():
        nom=etiquetas.get(r.modelo,r.modelo)
        if r.ganador_por_cv: nom=r'\textbf{'+nom+'}'
        b.append(f'{nom} & {r.f1_cv_media:.3f} & {r.f1_cv_desv:.3f} & {r.mcc:.3f} '+r'\\')
    b.extend([r'\bottomrule',r'\end{tabular}'])
    (out/'comparacion_cv.tex').write_text('\n'.join(b)+'\n',encoding='utf-8')
    vv=run['fold_rows'].pivot(index='fold',columns='modelo',values='f1_macro')
    bb=[r'\begin{tabular}{lrrr}',r'\toprule',r'Pliegue & Decision Tree & Random Forest & XGBoost \\',r'\midrule']
    for k in sorted(vv.index):
        bb.append(f'{int(k)+1} & {vv.loc[k,"decision_tree"]:.3f} & {vv.loc[k,"random_forest"]:.3f} & {vv.loc[k,"xgboost"]:.3f} '+r'\\')
    bb.extend([r'\bottomrule',r'\end{tabular}'])
    (out/'f1_pliegues_tres_modelos.tex').write_text('\n'.join(bb)+'\n',encoding='utf-8')
    principales=['decision_tree','random_forest','xgboost']
    b=[r'\begin{tabular}{lrrrrrr}',r'\toprule',
       r'Modelo & $F_1$ macro CV & DE & Exactitud OOF & MCC OOF & $F_1$ FC & $F_1$ C \\',r'\midrule']
    for nombre in principales:
        r=lb.loc[lb.modelo.eq(nombre)].iloc[0]
        b.append(f'{etiquetas[nombre]} & {r.f1_cv_media:.3f} & {r.f1_cv_desv:.3f} & {r.accuracy:.3f} & {r.mcc:.3f} & {r.f1_flexion_cortante:.3f} & {r.f1_cortante:.3f} '+r'\\')
    b.extend([r'\bottomrule',r'\end{tabular}'])
    (out/'comparacion_clasificadores.tex').write_text('\n'.join(b)+'\n',encoding='utf-8')
    b=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Conjunto & $n$ & Flexión & Flexión-cortante & Cortante \\',r'\midrule']
    for t in ['train','test']:
        d=run[t];vals=[int((d.falla==i).sum()) for i in range(3)]
        b.append(f'{"Entrenamiento" if t=="train" else "Prueba reservada"} & {len(d)} & {vals[0]} & {vals[1]} & {vals[2]} '+r'\\')
    b.extend([r'\bottomrule',r'\end{tabular}'])
    (out/'distribucion_particiones.tex').write_text('\n'.join(b)+'\n',encoding='utf-8')
    b=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Modelo & Exactitud & $F_1$ macro & MCC & Recall cortante \\',r'\midrule',
       f'{etiquetas.get(run["winner"],run["winner"])} & {test.accuracy:.3f} & {test.f1_macro:.3f} & {test.mcc:.3f} & {test.recall_cortante:.3f} '+r'\\',r'\bottomrule',r'\end{tabular}']
    (out/'prueba_ganador.tex').write_text('\n'.join(b)+'\n',encoding='utf-8')
    sd=run['study_summary']
    rows=[r'\begin{tabular}{lrr}',r'\toprule',r'Esquema de agrupación & $F_1$ macro CV & DE \\',r'\midrule',
          f'Huella de entradas idénticas & {sd["f1_huella_mean"]:.3f} & {sd["f1_huella_std"]:.3f} '+r'\\',
          f'Estudio experimental & {sd["f1_study_mean"]:.3f} & {sd["f1_study_std"]:.3f} '+r'\\',
          r'\bottomrule',r'\end{tabular}']
    (out/'sensibilidad_estudios.tex').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    t=run['study_all'].groupby('modelo').f1_macro.agg(['mean','std'])
    b=[r'\begin{tabular}{lrrrr}',r'\toprule',
       r'Modelo & CV por huella & DE & CV por estudio & DE \\',r'\midrule']
    for nom in principales:
        v=lb.loc[lb.modelo.eq(nom)].iloc[0]; k=t.loc[nom]
        b.append(f'{etiquetas[nom]} & {v.f1_cv_media:.3f} & {v.f1_cv_desv:.3f} & {k["mean"]:.3f} & {k["std"]:.3f} '+r'\\')
    b.extend([r'\bottomrule',r'\end{tabular}'])
    (out/'comparacion_por_estudio.tex').write_text('\n'.join(b)+'\n',encoding='utf-8')

    best=lb.iloc[0]
    name_best=etiquetas.get(run['winner'],run['winner'])
    sd=run['study_summary']
    valores={
        'ModelWinner': name_best,
        'CvFone': f'{best.f1_cv_media:.3f}',
        'CvStd': f'{best.f1_cv_desv:.3f}',
        'TestFone': f'{test.f1_macro:.3f}',
        'TestAccuracy': f'{test.accuracy:.3f}',
        'TestBalanced': f'{test.balanced_accuracy:.3f}',
        'TestMcc': f'{test.mcc:.3f}',
        'TestCRecall': f'{test.recall_cortante:.3f}',
        'TestN': str(m['n_test']),
        'TrainN': str(m['n_train']),
        'StudyFone': f'{sd["f1_study_mean"]:.3f}',
        'StudyStd': f'{sd["f1_study_std"]:.3f}',
        'HuellaFone': f'{sd["f1_huella_mean"]:.3f}',
        'EtaPQuartilInferior': f'{run["train"].carga_axial_norm.quantile(.25):.3f}',
        'EtaPQuartilSuperior': f'{run["train"].carga_axial_norm.quantile(.75):.3f}',
    }
    pt = run['pred_test']
    for sufijo, i in [('F', 0), ('FC', 1), ('C', 2)]:
        mask = pt.real.eq(i)
        valores[f'TestN{sufijo}'] = str(int(mask.sum()))
        valores[f'TestCorrect{sufijo}'] = str(int((mask & pt.predicho.eq(i)).sum()))
    idx=lb.set_index('modelo')
    for key,nom in [('DT','decision_tree'),('RF','random_forest'),('XGB','xgboost'),('MLP','mlp')]:
        r=idx.loc[nom]
        valores[key+'CvFone']=f'{r.f1_cv_media:.3f}'
        valores[key+'CvStd']=f'{r.f1_cv_desv:.3f}'
        valores[key+'Mcc']=f'{r.mcc:.3f}'
        valores[key+'Accuracy']=f'{r.accuracy:.3f}'
        valores[key+'FoneC']=f'{r.f1_cortante:.3f}'
        valores[key+'FoneFC']=f'{r.f1_flexion_cortante:.3f}'
        valores[key+'RecallC']=f'{r.recall_cortante:.3f}'
        valores[key+'RecallFC']=f'{r.recall_flexion_cortante:.3f}'
        valores[key+'FoneF']=f'{r.f1_flexion:.3f}'
    for key,nom in [('DT','decision_tree'),('RF','random_forest'),('XGB','xgboost')]:
        rr=t.loc[nom]
        valores[key+'EstudioFone']=f'{rr["mean"]:.3f}'
        valores[key+'EstudioStd']=f'{rr["std"]:.3f}'
    from sklearn.metrics import confusion_matrix
    yy=run['train'].falla.to_numpy()
    for pref,name in [('DT','decision_tree'),('RF','random_forest'),('XGB','xgboost')]:
        prediction=run['oof_cache'][name][0]
        cm=confusion_matrix(yy,prediction,labels=[0,1,2])
        valores[pref+'CorrectF']=str(int(cm[0,0]))
        valores[pref+'CorrectFC']=str(int(cm[1,1]))
        valores[pref+'CorrectC']=str(int(cm[2,2]))
        valores[pref+'CtoFC']=str(int(cm[2,1]))
        valores[pref+'CtoF']=str(int(cm[2,0]))
    y=run['train'].falla.to_numpy()
    a=run['oof_cache']['random_forest'][0]==y
    b=run['oof_cache']['xgboost'][0]==y
    valores['BothCorrect']=str(int((a & b).sum()))
    valores['BothIncorrect']=str(int((~a & ~b).sum()))
    valores['RfOnlyCorrect']=str(int((a & ~b).sum()))
    valores['XgbOnlyCorrect']=str(int((~a & b).sum()))
    shp=ROOT/'resultados/metricas'/'shap_importancias.csv'
    if shp.exists():
        top=pd.read_csv(shp).sort_values('participacion_pct',ascending=False).head(4)
        nombres_var={'esbeltez_L_H':r'$L/H$','espaciamiento_s_H':r'$s/H$',
                     'fc_mpa':r"$f'_c$",'carga_axial_norm':r'$\eta_P$',
                     'rho_longitudinal':r'$\rho_l$','fy_long_mpa':r'$f_{yl,eq}$',
                     'fy_trans_mpa':r'$f_{yt}$','rho_transversal':r'$\rho_{sh}$',
                     'relacion_B_H':r'$B/H$'}
        sufijos=['One','Two','Three','Four']
        for sufijo,(_,r) in zip(sufijos,top.iterrows()):
            valores[f'ShapVar{sufijo}']=nombres_var.get(r.variable,str(r.variable))
            valores[f'ShapPct{sufijo}']=f'{float(r.participacion_pct):.1f} \\%'
    macros='\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in valores.items())+'\n'
    (out/'indicadores_automaticos.tex').write_text(macros,encoding='utf-8')
    print('  [OK] Tablas LaTeX: resultados/tablas/*.tex')


def main():
    ap=argparse.ArgumentParser(description='PEER: inspección, entrenamiento, figuras y paper LaTeX.')
    ap.add_argument('comando',nargs='?',choices=['inspeccionar','entrenar','todo'],default='todo')
    args=ap.parse_args(); cfg=config()
    datos=inspeccionar(cfg)
    if args.comando=='inspeccionar':return
    run=entrenar(datos,cfg,ROOT)
    if args.comando=='todo':
        generar_figuras(datos,run,cfg,ROOT)
        shp=ROOT/'resultados/metricas/shap_importancias.csv'
        if shp.exists():
            top=pd.read_csv(shp).sort_values('participacion_pct',ascending=False)
            top[['variable','participacion_pct']].to_csv(ROOT/'resultados/metricas/orden_shap.csv',index=False)
    tex_tablas(run)

    print(f"GANADOR (solo CV): {run['winner']} | "
          f"F1 CV {float(run['lb'].iloc[0].f1_cv_media):.3f}")
    print('Prueba: consultar resultados/metricas/prueba_modelo_seleccionado.csv')


if __name__=='__main__':
    main()