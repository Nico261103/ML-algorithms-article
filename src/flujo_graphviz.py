from pathlib import Path
from graphviz import Source

DOT_FILE = Path(__file__).with_name('flujo_metodologico.dot')


def generar_flujo(directorio: Path):
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    src = Source(DOT_FILE.read_text(encoding='utf-8'), engine='neato')
    for formato in ('pdf', 'svg'):
        src.render(filename='00_flujo_metodologico', directory=str(directorio),
                   format=formato, neato_no_op=2, cleanup=True)
    return directorio / '00_flujo_metodologico.pdf'


if __name__ == '__main__':
    generar_flujo(Path(__file__).resolve().parents[1] / 'resultados' / 'figuras')
