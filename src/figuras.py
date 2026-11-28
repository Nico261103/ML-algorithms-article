from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from .datos import NOMBRES,CLASES

AZUL='#173b5f'; TURQUESA='#008d95'; DORADO='#c58e35'; ROJO='#bf4860'
COLORES=[AZUL,TURQUESA,ROJO]
SUAVES=['#dfebf6','#d5f0ed','#fae0e3']


def estilo():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.labelsize':10,
        'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':False,'figure.facecolor':'white','savefig.facecolor':'white',
        'pdf.fonttype':42,'ps.fonttype':42,'xtick.labelsize':9,'ytick.labelsize':9,
        'figure.constrained_layout.use':True})


def rotulos_paneles(axs):
    import string
    for tag, ax in zip(string.ascii_lowercase, np.asarray(axs).flat):
        ax.text(-0.055, 1.015, f'({tag})', transform=ax.transAxes,
                va='bottom', ha='left', fontsize=10, fontweight='bold',
                color='#101828', clip_on=False, zorder=30)


def guardar(fig, nombre, out, dpi):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/(nombre+'.svg'),dpi=dpi,facecolor='white',bbox_inches='tight')
    plt.close(fig)


def figura_muestra(df, out, dpi):
    valores=df.falla.value_counts().reindex([0,1,2],fill_value=0).to_numpy()
    fig,ax=plt.subplots(figsize=(8.0,3.5))
    b=ax.barh(CLASES, valores,color=COLORES,height=.60)
    ax.invert_yaxis(); ax.set_xlim(0,max(valores)*1.21)
    ax.set_xlabel('Número de ensayos experimentales')
    for bar,val in zip(b,valores):
        ax.text(bar.get_width()+3,bar.get_y()+bar.get_height()/2,f'{val}  ({val/len(df):.1%})',va='center',fontsize=10,fontweight='bold',color=AZUL)
    guardar(fig,'01_distribucion_clases',out,dpi)


def figura_datos(df,cols,out,dpi):
    import matplotlib.lines as mlines
    elementos=['esbeltez_L_H','rho_longitudinal','espaciamiento_s_H','carga_axial_norm']
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.4))
    for ax,col in zip(axes.flat,elementos):
        series=[df.loc[df.falla.eq(i),col].dropna().to_numpy() for i in range(3)]
        b=ax.boxplot(series,positions=[0,1,2],patch_artist=True,widths=.48,
                     showfliers=False,medianprops={'color':'black','linewidth':1.3})
        for patch,color in zip(b['boxes'],SUAVES):
            patch.set_facecolor(color);patch.set_edgecolor(AZUL)
        for j,values in enumerate(series):
            rng=np.random.default_rng(500+j)
            ax.scatter(j+rng.uniform(-.16,.16,len(values)),values,
                       s=11,alpha=.43,color=COLORES[j],edgecolor='none')
        ax.set_xticks([0,1,2],['F','FC','C'])
        ax.set_ylabel(NOMBRES[col]);ax.grid(axis='y',alpha=.14)
    rotulos_paneles(axes)
    guardar(fig,'02_distribuciones_fisicas',out,dpi)
    corr=df[cols].corr(method='spearman')
    fig,ax=plt.subplots(figsize=(9,7.5))
    im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(cols)),[NOMBRES[c] for c in cols],rotation=45,ha='right')
    ax.set_yticks(range(len(cols)),[NOMBRES[c] for c in cols])
    for i in range(len(cols)):
        for j in range(len(cols)):
            v=corr.iloc[i,j]
            ax.text(j,i,f'{v:.2f}',va='center',ha='center',color='white' if abs(v)>.60 else '#1d344c',fontsize=7.5)
    fig.colorbar(im,ax=ax,label='ρ de Spearman',shrink=.75)
    guardar(fig,'03_correlaciones',out,dpi)


def _nube(ax, df, xx, yy, estado=None):
    for i,c in enumerate(COLORES):
        d=df[df.falla.eq(i)]
        ax.scatter(d[xx],d[yy],c=c,label=f'{CLASES[i]} (n={len(d)})',s=36,alpha=.73,
                   marker=['o','s','^'][i],edgecolors='white',linewidths=.45,zorder=4)
    ax.set_xlabel(NOMBRES[xx]);ax.set_ylabel(NOMBRES[yy]);ax.grid(alpha=.15)


def figura_nube(df, train,test,cols, out,dpi):
    x,y='esbeltez_L_H','rho_longitudinal'
    fig,axes=plt.subplots(1,2,figsize=(12.0,4.5),sharex=True,sharey=True)
    _nube(axes[0],train,x,y);_nube(axes[1],test,x,y)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='outside lower center',frameon=False)
    rotulos_paneles(axes)
    guardar(fig,'04_datos_entrenamiento_prueba',out,dpi)


def figura_comparacion(lb,folds,out,dpi):
    order=lb.sort_values('f1_cv_media',ascending=True)
    fig,ax=plt.subplots(figsize=(8.5,4.4))
    name={'dummy':'Referencia trivial','decision_tree':'Decision Tree','random_forest':'Random Forest',
          'xgboost':'XGBoost','mlp':'MLP (DL)'}
    xs=order.f1_cv_media.to_numpy();ys=np.arange(len(order))
    bars=ax.barh(ys,xs,xerr=order.f1_cv_desv.to_numpy(),color=[TURQUESA if g else AZUL for g in order.ganador_por_cv],height=.60,
                 capsize=4,error_kw={'ecolor':ROJO,'elinewidth':1.3})
    ax.set_yticks(ys,[name.get(x,x) for x in order.modelo])
    ax.set_xlim(0,min(1, max(xs+order.f1_cv_desv.to_numpy())+.10))
    ax.set_xlabel('F1 macro promedio en CV (± desviación entre pliegues)')
    for i,n in enumerate(xs): ax.text(min(n+.009,.98),i,f'{n:.3f}',va='center',color=AZUL,fontweight='bold')
    ax.grid(axis='x',alpha=.17)
    guardar(fig,'05_modelos_validacion_cruzada',out,dpi)


def figura_confusiones(run, out,dpi):
    train=run['train'];test=run['test']; lb=run['lb']; ganador=run['winner']
    cuales=['decision_tree','random_forest','xgboost',ganador]
    titles=['Decision Tree · CV','Random Forest · CV','XGBoost · CV',f'Seleccionado · PRUEBA ({ganador})']
    fig,axes=plt.subplots(2,2,figsize=(8.6,6.5))
    for i,(ax,nombre,titulo) in enumerate(zip(axes.flat,cuales,titles)):
        if i==3:
            tru=test.falla.to_numpy(); pred=run['pred_test'].predicho.to_numpy()
        else:
            tru=train.falla.to_numpy();pred=run['oof_cache'][nombre][0]
        cm=confusion_matrix(tru,pred,labels=[0,1,2])
        im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(cm.max(),1))
        for j in range(3):
            for k in range(3):
                ax.text(k,j,str(cm[j,k]),ha='center',va='center',fontsize=13,fontweight='bold',
                        color='white' if cm[j,k]>cm.max()/2 else '#183b5c')
        ax.set_xticks([0,1,2],['F','FC','C']);ax.set_yticks([0,1,2],['F','FC','C'])
        ax.set_xlabel('Predicción');ax.set_ylabel('Experimental')
    rotulos_paneles(axes)
    guardar(fig,'06_matrices_confusion',out,dpi)


def _rejilla(model,train,cols,par,conf):
    x,y=par
    quantiles=conf['figuras']['intervalos_cuantiles'];n=conf['figuras']['resolucion_mapa']
    lo_x,hi_x=np.quantile(train[x],quantiles);lo_y,hi_y=np.quantile(train[y],quantiles)
    rx=hi_x-lo_x;ry=hi_y-lo_y
    xx=np.linspace(lo_x-.06*rx,hi_x+.06*rx,n)
    yy=np.linspace(lo_y-.06*ry,hi_y+.06*ry,n)
    xxg,yyg=np.meshgrid(xx,yy)
    med=train[cols].median(numeric_only=True)
    z=pd.DataFrame(np.tile(med.to_numpy(),(xxg.size,1)),columns=cols)
    z[x]=xxg.ravel();z[y]=yyg.ravel()
    probs=model.predict_proba(z).reshape(len(yy),len(xx),3)
    return xx,yy,xxg,yyg,probs,med


def figura_frontera(run,cfg,out,dpi,par,nombre,etiqueta):
    cols=cfg['datos']['variables'];train=run['train'];model=run['xgboost']
    x,y,xx,yy,probs,med=_rejilla(model,train,cols,par,cfg)
    clase=probs.argmax(axis=2)
    confianza=probs.max(axis=2)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    axs[0].pcolormesh(x,y,clase,cmap=ListedColormap(SUAVES),shading='auto',vmin=0,vmax=2)
    axs[0].contour(xx,yy,clase,levels=[.5,1.5],colors=['#2d4358'],linewidths=1.35,alpha=.9)
    for i in range(3):
        d=train[train.falla.eq(i)]
        axs[0].scatter(d[par[0]],d[par[1]],s=21,alpha=.50,color=COLORES[i],
                       marker=['o','s','^'][i],edgecolor='white',linewidths=.35)
    im=axs[1].contourf(xx,yy,confianza,levels=np.linspace(1/3,1,15),vmin=1/3,vmax=1,cmap='Reds')
    axs[1].contour(xx,yy,confianza,levels=[.5,.7,.9],colors=AZUL,alpha=.6,linewidths=.65)
    cbar=fig.colorbar(im,ax=axs[1],shrink=.8);cbar.set_label('Máxima probabilidad predicha')
    for ax in axs:
        ax.set_xlabel(NOMBRES[par[0]]);ax.set_ylabel(NOMBRES[par[1]])
    fig.legend(handles=[Patch(facecolor=SUAVES[i],edgecolor=COLORES[i],label=CLASES[i]) for i in range(3)],ncol=3,
               frameon=False,loc='outside lower center')
    rotulos_paneles(axs)
    guardar(fig,nombre,out,dpi)
    return (x,y,xx,yy,probs)


def figura_probabilidades(run,cfg,out,dpi):
    cols=cfg['datos']['variables'];train=run['train'];model=run['xgboost']
    par=cfg['figuras']['mapa_variables']
    x,y,xx,yy,prob,med=_rejilla(model,train,cols,par,cfg)
    fig,axs=plt.subplots(1,3,figsize=(14.7,4.1),sharey=True,sharex=True)
    for k,ax in enumerate(axs):
        im=ax.contourf(xx,yy,prob[:,:,k],levels=np.linspace(0,1,21),vmin=0,vmax=1,cmap=['Blues','BuGn','Reds'][k])
        line=ax.contour(xx,yy,prob[:,:,k],levels=[.2,.5,.8],colors='white',linewidths=.75)
        ax.clabel(line,fmt='%.1f',fontsize=7)
        ax.set_xlabel(NOMBRES[par[0]])
    axs[0].set_ylabel(NOMBRES[par[1]])
    for k,ax in enumerate(axs):
        ax.text(.98,.98,CLASES[k],transform=ax.transAxes,ha='right',va='top', fontsize=9, color='#111827',
                bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=1.8))
    fig.colorbar(im,ax=axs,shrink=.8,label='Probabilidad estimada (no calibrada)')
    rotulos_paneles(axs)
    guardar(fig,'09_probabilidades_tres_clases',out,dpi)


def figura_pdp(run,cfg,out,dpi):
    train=run['train'];model=run['xgboost'];cols=cfg['datos']['variables']
    vars=['esbeltez_L_H','espaciamiento_s_H']
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    for ax,var in zip(axs,vars):
        rango=np.linspace(*np.quantile(train[var],[.05,.95]),55)
        result=[]
        for v in rango:
            X=train[cols].copy();X[var]=v
            result.append(model.predict_proba(X).mean(axis=0))
        result=np.asarray(result)
        for c in range(3): ax.plot(rango,result[:,c],label=CLASES[c],color=COLORES[c],lw=2.2)
        ax.set_ylim(-.02,1.02);ax.set_xlabel(NOMBRES[var]);ax.set_ylabel('Probabilidad promedio estimada')
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    rotulos_paneles(axs)
    guardar(fig,'10_dependencia_parcial',out,dpi)


def figura_shap(run,cfg,out,dpi):
    import shap
    model=run['model'];X=run['train'][cfg['datos']['variables']]
    transformed=model.named_steps['escalar'].transform(model.named_steps['imputar'].transform(X))
    exp=shap.TreeExplainer(model.named_steps['clasificador'])
    values=exp.shap_values(transformed)
    arr=np.asarray(values)
    if arr.ndim!=3 or arr.shape[2]!=3: raise ValueError(f'Forma SHAP inesperada {arr.shape}')
    imp=np.abs(arr).mean(axis=0)
    df=pd.DataFrame(imp,columns=['Flexión','Flexión-cortante','Cortante'],index=X.columns)
    df['total']=imp.sum(axis=1)
    df=df.sort_values('total',ascending=True)
    fig,ax=plt.subplots(figsize=(9,5.6))
    start=np.zeros(len(df))
    for i,c in enumerate(CLASES):
        vals=df[c].to_numpy();ax.barh(np.arange(len(df)),vals,left=start,height=.68,
                                     color=COLORES[i],label=c);start+=vals
    ax.set_yticks(np.arange(len(df)),[NOMBRES[c] for c in df.index])
    ax.set_xlabel('Media de |SHAP| (suma por clases; margen raw del modelo)')
    ax.legend(loc='lower right',frameon=False);ax.grid(axis='x',alpha=.12)
    guardar(fig,'11_shap_importancia_global',out,dpi)
    imp_table=df.iloc[::-1].copy()
    imp_table['participacion_pct']=100*imp_table['total']/imp_table['total'].sum()
    imp_table.rename_axis('variable').reset_index().to_csv(out.parent/'metricas'/'shap_importancias.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(10.6,4.2))
    for ax,variable in zip(axs,['esbeltez_L_H','espaciamiento_s_H']):
        idx=list(X.columns).index(variable)
        sc=ax.scatter(X[variable],arr[:,idx,2],c=X['carga_axial_norm'],cmap='viridis',
                      s=27,alpha=.75,edgecolor='white',linewidth=.2)
        ax.axhline(0,color='#63798d',lw=1,linestyle='--');ax.set_xlabel(NOMBRES[variable]);ax.set_ylabel('SHAP · cortante (margen raw)')
    fig.colorbar(sc,ax=axs,label="Carga axial P/(BH f'c)",shrink=.8)
    rotulos_paneles(axs)
    guardar(fig,'12_shap_dependencias',out,dpi)


def figura_calibracion_oof(run,out,dpi):
    y=run['train'].falla.to_numpy();pred, prob=run['oof_cache']['xgboost']
    confianza=prob.max(axis=1);correcto=(y==pred).astype(float)
    breaks=np.linspace(0,1,7)
    rows=[]
    for i in range(len(breaks)-1):
        mask=(confianza>=breaks[i])&(confianza<breaks[i+1] if i<len(breaks)-2 else confianza<=breaks[i+1])
        if mask.sum(): rows.append((confianza[mask].mean(),correcto[mask].mean(),mask.sum()))
    fig,ax=plt.subplots(figsize=(6.2,5.1)); ax.plot([0,1],[0,1],'--',color='#9ba9b6',label='Calibración ideal')
    ax.plot([r[0] for r in rows],[r[1] for r in rows],'-o',color=TURQUESA,lw=2.1,ms=7,label='XGBoost · OOF')
    for x,y2,n in rows: ax.annotate(f'n={n}',(x,y2),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set(xlim=(0,1.03),ylim=(0,1.03),xlabel='Confianza media del modelo',ylabel='Fracción de predicciones correctas',
           )
    ax.grid(alpha=.18);ax.legend(frameon=False)
    guardar(fig,'13_diagnostico_calibracion',out,dpi)


def figura_casos(run,cfg,out,dpi):
    train=run['train']; pred,proba=run['oof_cache']['xgboost']
    p=train.copy();p['correcto']=p.falla.eq(pred)
    x,y=cfg['figuras']['mapa_variables']
    fig,ax=plt.subplots(figsize=(7.4,5.1))
    for c in range(3):
        d=p[(p.falla==c)&p.correcto]
        ax.scatter(d[x],d[y],color=COLORES[c],marker=['o','s','^'][c],
                   s=38,alpha=.67,label=CLASES[c]+' · correcto',edgecolor='white',linewidth=.5)
    err=p[~p.correcto]
    ax.scatter(err[x],err[y],facecolors='none',edgecolors='#111827',s=145,linewidth=1.6,
               marker='o',label=f'Error CV (n={len(err)})',zorder=6)
    ax.set_xlabel(NOMBRES[x]);ax.set_ylabel(NOMBRES[y])
    ax.grid(alpha=.15);ax.legend(ncol=2,fontsize=8,loc='best',frameon=False)
    guardar(fig,'14_errores_xgboost_oof',out,dpi)


def figura_dos_variables_auxiliar(run,cfg,out,dpi):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.impute import SimpleImputer
    from sklearn.utils.class_weight import compute_sample_weight
    from .modelos import construir_modelo
    train=run['train']
    par=cfg['figuras']['mapa_variables']; X=train[par]; y=train.falla.to_numpy()
    linear=Pipeline([('imputar',SimpleImputer(strategy='median')),
                     ('escalar',StandardScaler()),
                     ('clasificador',LogisticRegression(max_iter=1200,class_weight='balanced',C=1.0))])
    linear.fit(X,y)
    xgb=construir_modelo('xgboost',cfg,int(cfg['particion']['semilla']))
    xgb.fit(X,y,clasificador__sample_weight=compute_sample_weight('balanced',y))
    xx=np.linspace(*np.quantile(train[par[0]],[.03,.97]),135)
    yy=np.linspace(*np.quantile(train[par[1]],[.03,.97]),135)
    a,b=np.meshgrid(xx,yy)
    grid=pd.DataFrame({par[0]:a.ravel(),par[1]:b.ravel()})
    fig,axs=plt.subplots(1,2,figsize=(12,4.7),sharex=True,sharey=True)
    for ax,model in zip(axs,[linear,xgb]):
        pred=model.predict(grid).reshape(a.shape)
        ax.pcolormesh(a,b,pred,cmap=ListedColormap(SUAVES),shading='auto',vmin=0,vmax=2)
        ax.contour(a,b,pred,levels=[.5,1.5],colors='#273f52',linewidths=1.4)
        for i in range(3):
            d=train[train.falla.eq(i)]
            ax.scatter(d[par[0]],d[par[1]],s=22,alpha=.57,color=COLORES[i],
                       marker=['o','s','^'][i],edgecolor='white',linewidth=.3)
        ax.set(xlabel=NOMBRES[par[0]],ylabel=NOMBRES[par[1]])
    fig.legend(handles=[Patch(facecolor=SUAVES[i],edgecolor=COLORES[i],label=CLASES[i]) for i in range(3)],
               ncol=3,frameon=False,loc='outside lower center')
    rotulos_paneles(axs)
    guardar(fig,'15_fronteras_auxiliares_2D',out,dpi)


def figura_curvas_entrenamiento(run,cfg,out,dpi):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    train=run['train']; cols=cfg['datos']['variables']
    X=train[cols];y=train.falla.to_numpy(); seed=int(cfg['particion']['semilla'])
    cv=StratifiedKFold(n_splits=int(cfg['particion']['pliegues_cv']),shuffle=True,random_state=seed+100)
    params=run.get('mejores_params',{}).get('xgboost',{})
    params={k.split('__',1)[1] if '__' in k else k:v for k,v in params.items()}
    curves=[]
    for k,(a,b) in enumerate(cv.split(X,y)):
        imput=SimpleImputer(strategy='median').fit(X.iloc[a])
        esc=StandardScaler().fit(imput.transform(X.iloc[a]))
        xa=esc.transform(imput.transform(X.iloc[a]));xb=esc.transform(imput.transform(X.iloc[b]))
        base=dict(cfg['modelos']['xgboost']);base.update(params)
        est=XGBClassifier(**base,objective='multi:softprob',num_class=3,
                         eval_metric='mlogloss',random_state=seed+k,n_jobs=1,tree_method='hist')
        est.fit(xa,y[a],eval_set=[(xa,y[a]),(xb,y[b])],verbose=False)
        scores=est.evals_result()
        curves.append((np.asarray(scores['validation_0']['mlogloss']),np.asarray(scores['validation_1']['mlogloss'])))
    c=np.asarray(curves)
    fig,ax=plt.subplots(figsize=(8.2,4.4))
    for j,color,lab in [(0,AZUL,'Ajuste en pliegues'),(1,ROJO,'Validación fuera de pliegue')]:
        m=c[:,j,:].mean(axis=0);sd=c[:,j,:].std(axis=0,ddof=1)
        xs=np.arange(1,len(m)+1)
        ax.plot(xs,m,color=color,label=lab,lw=2)
        ax.fill_between(xs,np.maximum(0,m-sd),m+sd,color=color,alpha=.12)
    ax.set_xlabel('Número de iteraciones / árboles XGBoost')
    ax.set_ylabel('Pérdida logarítmica multiclase (log-loss)')
    ax.grid(alpha=.15);ax.legend(frameon=False)
    guardar(fig,'16_curvas_aprendizaje_xgboost',out,dpi)


def figura_incertidumbre_clases(run,out,dpi):
    from math import sqrt
    y=run['test'].falla.to_numpy()
    pred=run['pred_test'].predicho.to_numpy()
    rows=[]; z=1.959963984540054
    for i,clase in enumerate(CLASES):
        mask=y==i; n=int(mask.sum()); ok=int((pred[mask]==i).sum())
        p=ok/n; den=1+z*z/n
        centro=(p+z*z/(2*n))/den
        radio=z*sqrt(p*(1-p)/n + z*z/(4*n*n))/den
        rows.append((clase,n,ok,p,max(0,centro-radio),min(1,centro+radio)))
    fig,ax=plt.subplots(figsize=(7.5,3.7))
    ys=np.arange(len(rows))
    p=np.array([r[3] for r in rows]); low=np.array([r[4] for r in rows]); high=np.array([r[5] for r in rows])
    ax.errorbar(p,ys,xerr=np.vstack([np.maximum(p-low,0),np.maximum(high-p,0)]),fmt='o',markersize=7,
                capsize=4,elinewidth=1.6,color=AZUL,ecolor=AZUL)
    ax.set_yticks(ys, [f'{r[0]}  (n={r[1]})' for r in rows]);ax.invert_yaxis()
    ax.set(xlim=(-.05,1.05),xlabel='Sensibilidad (recall) en prueba reservada')
    ax.set_xticks([0,.2,.4,.6,.8,1]);ax.grid(axis='x',alpha=.16)
    for iy,r in enumerate(rows):
        ax.text(min(.93,r[3]+.025),iy-.13, f'{r[2]}/{r[1]}',fontsize=9)
    guardar(fig,'17_intervalos_recall_prueba',out,dpi)
    pd.DataFrame(rows,columns=['clase','n','aciertos','recall','wilson_inf_95','wilson_sup_95']).to_csv(
        Path(out).parent/'metricas'/'intervalos_recall_prueba.csv',index=False)


def figura_validacion_por_estudio(run,out,dpi):
    studies=run['study_df']['f1_macro'].to_numpy()
    fingerprint=run['fold_rows'].query('modelo == "xgboost"')['f1_macro'].to_numpy()
    fig,ax=plt.subplots(figsize=(7.5,4.3))
    series=[fingerprint,studies]
    for i,(values,color) in enumerate(zip(series,[AZUL,ROJO])):
        ax.scatter(np.full(len(values),i)+np.linspace(-.12,.12,len(values)), values,
                   color=color,alpha=.88,s=48,zorder=3)
        ax.errorbar(i,values.mean(),yerr=values.std(ddof=1),fmt='D',markersize=8,
                    color=color,capsize=5,elinewidth=1.8,zorder=5)
    ax.set_xticks([0,1],['CV estratificada','Estudios experimentales'])
    ax.set_ylabel('F1 macro en validación cruzada')
    ax.set_ylim(0,1.05)
    ax.grid(axis='y',alpha=.16)
    guardar(fig,'18_sensibilidad_grupos_estudio',out,dpi)


def figura_predicciones_oof(run,cfg,out,dpi):
    train=run['train']
    pred,prob=run['oof_cache']['xgboost']
    par=cfg['figuras']['mapa_variables']
    fig,axs=plt.subplots(1,2,figsize=(12,4.75),sharex=True,sharey=True)
    err=train.falla.to_numpy()!=pred
    for ax,clases in zip(axs,[train.falla.to_numpy(),pred]):
        for i in range(3):
            d=train.loc[clases==i]
            ax.scatter(d[par[0]],d[par[1]],color=COLORES[i],marker=['o','s','^'][i],
                       alpha=.73,s=34,edgecolor='white',linewidth=.45,zorder=3)
        d=train.loc[err]
        ax.scatter(d[par[0]],d[par[1]],facecolors='none',edgecolors='#111827',
                   marker='o',s=145,linewidth=1.2,zorder=6)
        ax.set_xlabel(NOMBRES[par[0]])
        ax.set_ylabel(NOMBRES[par[1]])
        ax.grid(alpha=.14)
    fig.legend(handles=[Patch(facecolor=COLORES[i],label=CLASES[i]) for i in range(3)],
               ncol=3,loc='outside lower center',frameon=False)
    rotulos_paneles(axs)
    guardar(fig,'19_categorizacion_real_predicha_xgboost_CV',out,dpi)


def figura_escenarios_carga_axial(run,cfg,out,dpi):
    train=run['train'];model=run['xgboost'];cols=cfg['datos']['variables']
    par=cfg['figuras']['mapa_variables']
    x,y,xx,yy,prob,med=_rejilla(model,train,cols,par,cfg)
    q=np.quantile(train.carga_axial_norm,[.25,.75])
    fig,axs=plt.subplots(2,2,figsize=(11.8,8.3),sharex=True,sharey=True)
    for j,value in enumerate(q):
        xdata=pd.DataFrame(np.tile(med.to_numpy(),(xx.size,1)),columns=cols)
        xdata[par[0]]=xx.ravel();xdata[par[1]]=yy.ravel()
        xdata['carga_axial_norm']=value
        probs=model.predict_proba(xdata).reshape(xx.shape[0],xx.shape[1],3)
        clase=probs.argmax(axis=2)
        upper=axs[0,j];lower=axs[1,j]
        upper.pcolormesh(x,y,clase,cmap=ListedColormap(SUAVES),vmin=0,vmax=2,shading='auto')
        upper.contour(xx,yy,clase,levels=[.5,1.5],colors='#30465b',linewidths=1.0)
        for i in range(3):
            subset=train[train.falla.eq(i)]
            upper.scatter(subset[par[0]],subset[par[1]],s=13,alpha=.34,
                          marker=['o','s','^'][i],color=COLORES[i],edgecolor='white',linewidth=.2)
        im=lower.contourf(xx,yy,probs[:,:,2],levels=np.linspace(0,1,21),cmap='Reds',vmin=0,vmax=1)
        lower.contour(xx,yy,probs[:,:,2],levels=[.2,.5,.8],colors='white',linewidths=.8)
    for ax in axs.flat:
        ax.set_xlabel(NOMBRES[par[0]])
        ax.set_ylabel(NOMBRES[par[1]])
    fig.legend(handles=[Patch(facecolor=SUAVES[i],edgecolor=COLORES[i],label=CLASES[i]) for i in range(3)],
               ncol=3,frameon=False,loc='outside lower center')
    fig.colorbar(im,ax=axs[1,:],shrink=.78,label='Probabilidad predicha de cortante')
    rotulos_paneles(axs)
    guardar(fig,'20_escenarios_carga_axial_xgboost',out,dpi)

def figura_comparativa_tres_modelos(run, out, dpi):
    names=['decision_tree','random_forest','xgboost']
    shown={'decision_tree':'Decision Tree','random_forest':'Random Forest','xgboost':'XGBoost'}
    colors={'decision_tree':'#517498','random_forest':'#078f88','xgboost':ROJO}
    train=run['train']
    lb=run['lb'].set_index('modelo')
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12.8,4.7),gridspec_kw={'width_ratios':[.95,1.3]})
    for i,n in enumerate(names):
        mu=float(lb.loc[n,'f1_cv_media']);sd=float(lb.loc[n,'f1_cv_desv'])
        ax1.errorbar(mu,i,xerr=sd,fmt='o',markersize=9,capsize=4,
                      linewidth=1.8,color=colors[n],label=shown[n])
        ax1.text(mu+.016,i,f'{mu:.3f}',fontsize=9,va='center',color='#23374a')
    ax1.set_yticks(range(3),[shown[n] for n in names]);ax1.invert_yaxis()
    ax1.set_xlim(.42,1.02);ax1.set_xlabel(r'$F_1$ macro CV (media $\pm$ DE)')
    ax1.grid(axis='x',alpha=.18)
    cl=['Flexión','Flexión--cortante','Cortante']
    x=np.arange(3);width=.23
    cols=['f1_flexion','f1_flexion_cortante','f1_cortante']
    for i,n in enumerate(names):
        vals=lb.loc[n,cols].to_numpy(dtype=float)
        ax2.bar(x+(i-1)*width,vals,width,color=colors[n],edgecolor='white',label=shown[n])
        for j,v in enumerate(vals):
            ax2.text(x[j]+(i-1)*width, v+.014,f'{v:.2f}',ha='center',va='bottom',fontsize=7.5,rotation=90,color='#294259')
    ncls=[int((train.falla==i).sum()) for i in range(3)]
    ax2.set_xticks(x,[f'Flexión\n(n={ncls[0]})',f'Flexión–cortante\n(n={ncls[1]})',
                      f'Cortante\n(n={ncls[2]})'])
    ax2.set_ylim(0,1.14);ax2.set_ylabel(r'$F_1$ por clase (OOF)')
    ax2.grid(axis='y',alpha=.16)
    ax2.legend(frameon=False,loc='upper right',ncol=3,bbox_to_anchor=(1.04,1.20),fontsize=8)
    rotulos_paneles([ax1,ax2]); guardar(fig,'21_comparativa_DT_RF_XGB',out,dpi)


def figura_acuerdo_rf_xgb(run, out, dpi):
    y=run['train'].falla.to_numpy()
    p_rf=run['oof_cache']['random_forest'][0]
    p_xgb=run['oof_cache']['xgboost'][0]
    v_rf=(p_rf==y);v_x=(p_xgb==y)
    tabla=np.array([[(v_rf&v_x).sum(),(v_rf&~v_x).sum()],
                    [(~v_rf&v_x).sum(),(~v_rf&~v_x).sum()]],dtype=int)
    fig,ax=plt.subplots(figsize=(5.7,4.9))
    im=ax.imshow(tabla,cmap='Blues',vmin=0,vmax=max(1,tabla.max()))
    ax.set_xticks([0,1],['Correcto','Incorrecto'])
    ax.set_yticks([0,1],['Correcto','Incorrecto'])
    ax.set_xlabel('XGBoost');ax.set_ylabel('Random Forest')
    for i in range(2):
        for j in range(2):
            v=tabla[i,j]
            ax.text(j,i,str(v),fontsize=17,ha='center',va='center',fontweight='bold',
                    color='white' if v>tabla.max()*.65 else '#152f49')
    fig.colorbar(im,ax=ax,shrink=.76,label='Número de ensayos OOF')
    guardar(fig,'22_acuerdo_RF_XGBoost_OOF',out,dpi)



def figura_fronteras_tres_modelos(run,cfg,out,dpi):
    par=cfg['figuras']['mapa_variables']
    cols=cfg['datos']['variables']
    train=run['train']
    fig,axs=plt.subplots(1,3,figsize=(14,4.65),sharex=True,sharey=True)
    nombres=['decision_tree','random_forest','xgboost']
    for i,(ax,nombre) in enumerate(zip(axs,nombres)):
        modelo=run['modelos_principales'][nombre]
        x,y,xx,yy,prob,_=_rejilla(modelo,train,cols,par,cfg)
        clase=prob.argmax(axis=2)
        ax.pcolormesh(x,y,clase,cmap=ListedColormap(SUAVES),vmin=0,vmax=2,shading='auto')
        ax.contour(xx,yy,clase,levels=[.5,1.5],colors='#243748',linewidths=1.10)
        for j in range(3):
            d=train.loc[train.falla.eq(j)]
            ax.scatter(d[par[0]],d[par[1]],marker=['o','s','^'][j],s=15,alpha=.4,
                       color=COLORES[j],edgecolor='white',linewidths=.25)
        ax.set_xlabel(NOMBRES[par[0]])
        if i==0: ax.set_ylabel(NOMBRES[par[1]])
    fig.legend(handles=[Patch(facecolor=SUAVES[i],edgecolor=COLORES[i],label=CLASES[i])
                        for i in range(3)],ncol=3,frameon=False,loc='outside lower center')
    for ax, etiqueta in zip(axs, ['(a) Decision Tree', '(b) Random Forest', '(c) XGBoost']):
        ax.text(-0.055, 1.015, etiqueta, transform=ax.transAxes,
                va='bottom', ha='left', fontsize=10, fontweight='bold',
                color='#1c3045', clip_on=False, zorder=30)
    guardar(fig,'23_fronteras_DT_RF_XGB',out,dpi)


def figura_permutacion_tres_modelos(run,cfg,out,dpi):
    fpath=Path(out).parent/'metricas'/'permutacion_validacion.csv'
    df=pd.read_csv(fpath)
    orden=['decision_tree','random_forest','xgboost']
    cols=cfg['datos']['variables']
    wide=df.groupby(['modelo','variable']).caida_f1_macro.mean().unstack('variable').reindex(index=orden,columns=cols)
    byfold=df.groupby(['modelo','variable','fold']).caida_f1_macro.mean().reset_index()
    sd=(byfold.groupby(['modelo','variable']).caida_f1_macro.std()
        .unstack('variable').reindex(index=orden,columns=cols)).fillna(0)
    order=wide.mean(axis=0).sort_values().index.tolist()
    fig,ax=plt.subplots(figsize=(9.4,5.7))
    y=np.arange(len(order));h=.24
    for j,(nombre,color) in enumerate(zip(orden,[AZUL,TURQUESA,ROJO])):
        mean=wide.loc[nombre,order].to_numpy(float)
        err=sd.loc[nombre,order].to_numpy(float)
        ax.barh(y+(j-1)*h,mean,height=h*.91,color=color,alpha=.83,
                xerr=err,error_kw={'ecolor':'#374151','elinewidth':.7,'capsize':1.4},
                label={'decision_tree':'Decision Tree','random_forest':'Random Forest','xgboost':'XGBoost'}[nombre])
    ax.set_yticks(y,[NOMBRES[c] for c in order]);ax.axvline(0,color='#475569',linewidth=.7)
    ax.set_xlabel('Caída de F1 macro al permutar la variable (validación)')
    ax.grid(axis='x',alpha=.13)
    ax.legend(frameon=False,ncol=3,loc='lower right')
    guardar(fig,'24_importancia_permutacion_DT_RF_XGB',out,dpi)
    rows=[]
    for nombre in orden:
        for var in cols:
            rows.append(dict(modelo=nombre,variable=var,media=float(wide.loc[nombre,var]),
                             desvestrepliegues=float(sd.loc[nombre,var])))
    pd.DataFrame(rows).to_csv(Path(out).parent/'metricas'/'importancia_permutacion_resumen.csv',index=False)


def figura_sensibilidad_estudios_tres_modelos(run,out,dpi):
    df=run['study_all'];folds=run['fold_rows']
    names=['decision_tree','random_forest','xgboost']
    fig,ax=plt.subplots(figsize=(8.6,4.7))
    ypos=np.arange(3)
    colors=[AZUL,TURQUESA]
    for j,(source,key,lab) in enumerate([(folds,'estratificada','CV estratificada'),(df,'estudio','Estudio experimental')]):
        means=[];std=[]
        for n in names:
            vals=source.loc[source.modelo.eq(n),'f1_macro'].to_numpy()
            means.append(vals.mean());std.append(vals.std(ddof=1))
        ax.errorbar(means,ypos+(j-.5)*.14,xerr=std,fmt='o',markersize=8,
                    capsize=3.5,elinewidth=1.3,color=colors[j],label=lab)
    ax.set_yticks(ypos,['Decision Tree','Random Forest','XGBoost'])
    ax.invert_yaxis();ax.set_xlim(0,1.05)
    ax.set_xlabel('F1 macro media en CV (± desviación entre pliegues)')
    ax.grid(axis='x',alpha=.15)
    ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.16),ncol=2,frameon=False)
    fig.subplots_adjust(bottom=0.26)
    guardar(fig,'25_comparacion_por_estudio_DT_RF_XGB',out,dpi)

def generar_figuras(datos,run,cfg,root):
    estilo();root=Path(root);out=root/'resultados'/'figuras';out.mkdir(exist_ok=True,parents=True)
    dpi=cfg['figuras']['dpi'];cols=cfg['datos']['variables']
    figura_flujo_metodologico(out,dpi)
    figura_muestra(datos,out,dpi)
    figura_datos(datos,cols,out,dpi)
    figura_nube(datos,run['train'],run['test'],cols,out,dpi)
    figura_comparacion(run['lb'],run['fold_rows'],out,dpi)
    figura_comparativa_tres_modelos(run,out,dpi)
    figura_acuerdo_rf_xgb(run,out,dpi)
    figura_fronteras_tres_modelos(run,cfg,out,dpi)
    figura_permutacion_tres_modelos(run,cfg,out,dpi)
    figura_sensibilidad_estudios_tres_modelos(run,out,dpi)
    figura_confusiones(run,out,dpi)
    figura_frontera(run,cfg,out,dpi,cfg['figuras']['mapa_variables'],'07_frontera_xgboost_LH_rhol',
                   'Mapa condicional de decisión · esbeltez y cuantía longitudinal')
    figura_frontera(run,cfg,out,dpi,cfg['figuras']['mapa_alternativo'],'08_frontera_xgboost_LH_sH',
                   'Mapa condicional de decisión · esbeltez y separación de estribos')
    figura_probabilidades(run,cfg,out,dpi)
    figura_pdp(run,cfg,out,dpi)
    try:
        figura_shap(run,cfg,out,dpi)
    except Exception as exc:
        warnings.warn(f'SHAP no generado: {exc}. Revise versión de shap/xgboost.')
        (out.parent/'metricas'/'error_shap.txt').write_text(str(exc),encoding='utf-8')
    figura_calibracion_oof(run,out,dpi)
    figura_casos(run,cfg,out,dpi)
    figura_dos_variables_auxiliar(run,cfg,out,dpi)
    figura_curvas_entrenamiento(run,cfg,out,dpi)
    figura_incertidumbre_clases(run,out,dpi)
    figura_validacion_por_estudio(run,out,dpi)
    figura_predicciones_oof(run,cfg,out,dpi)
    figura_escenarios_carga_axial(run,cfg,out,dpi)
    print('  [OK] PDF vectoriales y PNG en resultados/figuras/')


def figura_flujo_metodologico(out, dpi):
    from .flujo_graphviz import generar_flujo
    generar_flujo(out)