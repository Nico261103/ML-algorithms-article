from __future__ import annotations
import hashlib
import re
from pathlib import Path
import numpy as np
import pandas as pd

CLASES = ['Flexión', 'Flexión-cortante', 'Cortante']
CODIGO_PEER_A_INTERNO = {1: 0, 3: 1, 2: 2}
NOMBRES = {
    'fc_mpa': "f'c (MPa)", 'esbeltez_L_H': 'L/H (-)',
    'carga_axial_norm': "P/(BH f'c) (-)", 'rho_longitudinal': 'ρl (-)',
    'fy_long_mpa': 'fyl,eq (MPa)', 'fy_trans_mpa': 'fyt (MPa)',
    'rho_transversal': 'ρsh (-)', 'espaciamiento_s_H': 's/H (-)',
    'relacion_B_H': 'B/H (-)',
}


def numero(s):
    s = s.astype('string').str.strip().str.replace(',', '', regex=False)
    s = s.replace({'': pd.NA, '-': pd.NA, '--': pd.NA, 'N/A': pd.NA})
    return pd.to_numeric(s, errors='coerce').astype(float)


def estudio_de_nombre(nombre):
    m = re.search(r'^(.*?\b(?:19|20)\d{2})', str(nombre))
    return re.sub(r'\s+', ' ', m.group(1).strip(' ,;.') if m else str(nombre).split(',')[0])


def huella_registro(fila):
    cadena = '|'.join('NA' if pd.isna(v) else f'{float(v):.8f}' for v in fila)
    return hashlib.sha256(cadena.encode()).hexdigest()[:20]


def leer_y_preparar(ruta: Path, variables: list[str], elegibilidad: str):
    raw = pd.read_csv(ruta, sep='\t', encoding='utf-8-sig', dtype='string')
    raw.columns = [c.strip() for c in raw.columns]
    esperadas = ['No.', 'Specimen Name', 'Failure', "f'c (MPa)", 'Axial Load (kN)',
                 'B (mm)', 'H (mm)', 'L (mm)', 'Lsplice (mm)', 'Reinf Ratio',
                 'Vol Trans Reinf Ratio', 'Spacing (mm)', 'fyl corner (MPa)',
                 'fyl interm (MPa)', 'fyt (MPa)', 'Total # Bars',
                 'Diameter Corner (mm)', 'Diameter Interm (mm)']
    if not set(esperadas).issubset(raw.columns):
        raise ValueError(f'PEER: encabezados ausentes: {sorted(set(esperadas)-set(raw.columns))}')
    fc = numero(raw["f'c (MPa)"])
    b, h, L = numero(raw['B (mm)']), numero(raw['H (mm)']), numero(raw['L (mm)'])
    p = numero(raw['Axial Load (kN)'])
    fy_c, fy_i = numero(raw['fyl corner (MPa)']), numero(raw['fyl interm (MPa)'])
    n_total = numero(raw['Total # Bars'])
    n_corner = np.minimum(n_total, 4)
    n_interm = np.maximum(n_total - n_corner, 0)
    a_corner = np.pi * (numero(raw['Diameter Corner (mm)']) / 2) ** 2
    a_interm = np.pi * (numero(raw['Diameter Interm (mm)']) / 2) ** 2
    area_corner = n_corner*a_corner
    area_interm = n_interm*a_interm
    area_sum = area_corner + area_interm
    fy_eq = (area_corner*fy_c + area_interm*fy_i) / area_sum
    fy_eq = fy_eq.where(n_interm.gt(0), fy_c)
    etiqueta = numero(raw['Failure'])
    if not etiqueta.isin([1,2,3]).all():
        raise ValueError('Códigos Failure no esperados: PEER usa 1, 2, 3.')
    if (pd.concat([fc,b,h,L],axis=1)<=0).any().any() or pd.concat([fc,b,h,L],axis=1).isna().any().any():
        raise ValueError('Hay valores faltantes o no positivos en geometría o concreto.')
    df = pd.DataFrame({
        'id_peer': numero(raw['No.']).astype(int),
        'especimen': raw['Specimen Name'].astype(str),
        'estudio': raw['Specimen Name'].map(estudio_de_nombre),
        'codigo_falla_peer': etiqueta.astype(int),
        'falla': etiqueta.map(CODIGO_PEER_A_INTERNO).astype(int),
        'fc_mpa': fc,
        'esbeltez_L_H': L/h,
        'carga_axial_norm': p*1000.0/(fc*b*h),
        'rho_longitudinal': numero(raw['Reinf Ratio']),
        'fy_long_mpa': fy_eq.where(fy_eq>0),
        'fy_trans_mpa': numero(raw['fyt (MPa)']).replace(0,np.nan),
        'rho_transversal': numero(raw['Vol Trans Reinf Ratio']),
        'espaciamiento_s_H': numero(raw['Spacing (mm)'])/h,
        'relacion_B_H': b/h,
        'lspl_mm': numero(raw['Lsplice (mm)']),
    })
    df['exclusion'] = ''
    df.loc[df.lspl_mm.gt(0), 'exclusion'] = 'Empalme longitudinal'
    df.loc[df.fy_long_mpa.isna(), 'exclusion'] += '|fy longitudinal no disponible'
    if elegibilidad not in ('articulo_244','todos_253'):
        raise ValueError('elegibilidad: articulo_244 o todos_253')
    if elegibilidad == 'articulo_244':
        eleg = df.loc[df.exclusion.eq('')].copy()
    else:
        eleg = df.copy()
    for c in variables:
        if c not in eleg.columns: raise ValueError(f'Variable desconocida: {c}')
    if eleg.id_peer.duplicated().any(): raise ValueError('IDs PEER repetidos')
    eleg['huella'] = eleg[variables].apply(huella_registro, axis=1)
    contrad = eleg.groupby('huella')['falla'].nunique()
    ambiguas = set(contrad.loc[contrad.gt(1)].index)
    auditoria = {
        'registros_originales': int(len(df)), 'registros_elegibles': int(len(eleg)),
        'excluidos': int(len(df)-len(eleg)),
        'exclusion_empalmes': int(df.lspl_mm.gt(0).sum()),
        'exclusion_sin_fy_long': int(df.fy_long_mpa.isna().sum()),
        'recuento_clases': {CLASES[i]: int((eleg.falla==i).sum()) for i in range(3)},
        'grupos_huella_ambiguos': len(ambiguas),
        'registros_con_huella_ambigua': int(eleg.huella.isin(ambiguas).sum()),
        'faltantes_predictoras': {c: int(eleg[c].isna().sum()) for c in variables},
        'advertencia': 'No inferir causalidad; los grupos de entrada idéntica pueden tener etiquetas diferentes.',
    }
    return df, eleg, auditoria