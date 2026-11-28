import json
import os
import math
import hashlib

RAIZ = os.path.dirname(os.path.abspath(__file__))
OUTPUT_HTML = os.path.join(RAIZ, "index.html")

EXCLUIR_CARPETAS = {
    "__pycache__", ".git", ".vscode", ".pytest_cache", ".mypy_cache", "graphify-out",
}

MAX_ARCHIVOS_CON_ETIQUETA = 120


def hash_float(text, minimum=0.0, maximum=1.0):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    value = int(digest[:8], 16) / 0xFFFFFFFF
    return minimum + value * (maximum - minimum)


def color_extension(path):
    ext = os.path.splitext(path)[1].lower()

    colores = {
        ".py": "#5ff7ff",
        ".js": "#65dfff",
        ".ts": "#5daeff",
        ".tsx": "#65eaff",
        ".jsx": "#65eaff",
        ".html": "#5de4ff",
        ".css": "#718cff",
        ".scss": "#8876ff",
        ".json": "#5fffd2",
        ".md": "#9acfe0",
        ".ipynb": "#60e5ff",
        ".java": "#61b5ff",
        ".cpp": "#62ceff",
        ".c": "#70c7ff",
        ".cs": "#8997ff",
        ".sql": "#5bffe2"
    }

    return colores.get(ext, "#54eaff")


def normalizar_json(data):
    nodos = {}
    enlaces = set()

    if isinstance(data, dict) and "nodes" in data and "links" in data:
        for node in data["nodes"]:
            if not isinstance(node, dict):
                continue

            node_id = str(
                node.get("id")
                or node.get("path")
                or node.get("name")
                or ""
            )

            if not node_id:
                continue

            tipo = node.get("type", "file")

            nodos[node_id] = {
                "id": node_id,
                "name": node.get(
                    "name",
                    os.path.basename(node_id) or node_id
                ),
                "type": tipo
            }

        for link in data["links"]:
            if not isinstance(link, dict):
                continue

            source = link.get("source")
            target = link.get("target")

            if isinstance(source, dict):
                source = source.get("id")

            if isinstance(target, dict):
                target = target.get("id")

            if source is not None and target is not None:
                enlaces.add((str(source), str(target)))

        return nodos, enlaces

    if isinstance(data, dict):
        rutas = list(data.keys())

    elif isinstance(data, list):
        rutas = data

    else:
        raise ValueError("Formato JSON no compatible.")

    for item in rutas:
        if isinstance(item, dict):
            ruta = (
                item.get("path")
                or item.get("file")
                or item.get("id")
                or item.get("name")
            )
        else:
            ruta = str(item)

        if not ruta:
            continue

        ruta = ruta.replace("\\", "/").strip("/")

        if not ruta:
            continue

        partes = ruta.split("/")
        anterior = ""

        for i, parte in enumerate(partes):
            actual = (
                parte
                if not anterior
                else f"{anterior}/{parte}"
            )

            ultimo = i == len(partes) - 1
            tipo = "file" if ultimo else "folder"

            if actual not in nodos:
                nodos[actual] = {
                    "id": actual,
                    "name": parte,
                    "type": tipo
                }

            if anterior:
                enlaces.add((anterior, actual))

            anterior = actual

    return nodos, enlaces


def explorar_carpeta(raiz=RAIZ):
    raiz = os.path.abspath(raiz)
    nodos = {}
    enlaces = set()

    def agregar_ruta(ruta_rel, ultimo_es_archivo=True):
        partes = [p for p in ruta_rel.replace("\\", "/").split("/") if p]
        anterior = ""
        for i, parte in enumerate(partes):
            actual = parte if not anterior else f"{anterior}/{parte}"
            ultimo = (i == len(partes) - 1) and ultimo_es_archivo
            if actual not in nodos:
                nodos[actual] = {
                    "id": actual,
                    "name": parte,
                    "type": "file" if ultimo else "folder",
                }
            if anterior:
                enlaces.add((anterior, actual))
            anterior = actual
        return anterior

    for directorio, subcarpetas, archivos in os.walk(raiz):
        subcarpetas[:] = sorted(
            d for d in subcarpetas
            if d not in EXCLUIR_CARPETAS and not d.startswith(".")
        )

        rel_directorio = os.path.relpath(directorio, raiz).replace("\\", "/")
        if rel_directorio != ".":
            agregar_ruta(rel_directorio, ultimo_es_archivo=False)

        for nombre in sorted(archivos):
            ruta = os.path.join(directorio, nombre)
            ruta_rel = os.path.relpath(ruta, raiz).replace("\\", "/")
            agregar_ruta(ruta_rel)

    return nodos, enlaces


def padre_path(path):
    path = path.replace("\\", "/").strip("/")

    if "/" not in path:
        return None

    return path.rsplit("/", 1)[0]


def profundidad(path):
    return path.replace("\\", "/").count("/")


def generar_posiciones(nodos):
    posiciones = {}

    roots = [
        node_id
        for node_id in nodos
        if padre_path(node_id) not in nodos
    ]

    roots = sorted(roots)

    if len(roots) == 1:
        posiciones[roots[0]] = (0.0, 0.0, 0.0)

    else:
        radio = 8.0

        for i, node_id in enumerate(roots):
            angle = 2 * math.pi * i / max(len(roots), 1)

            posiciones[node_id] = (
                radio * math.cos(angle),
                radio * math.sin(angle),
                2.0 * math.sin(angle * 2)
            )

    pendientes = set(nodos) - set(posiciones)

    for _ in range(50):
        if not pendientes:
            break

        progreso = False

        for node_id in list(pendientes):
            parent = padre_path(node_id)

            if parent not in posiciones:
                continue

            px, py, pz = posiciones[parent]

            hermanos = sorted(
                [
                    candidate
                    for candidate in nodos
                    if padre_path(candidate) == parent
                ]
            )

            index = hermanos.index(node_id)
            total = max(len(hermanos), 1)

            depth = profundidad(node_id)
            tipo = nodos[node_id]["type"]

            if tipo == "folder":
                radius = max(
                    2.4,
                    4.3 - depth * 0.28
                )
            else:
                radius = max(
                    1.05,
                    2.2 - depth * 0.11
                )

            golden_angle = math.pi * (3.0 - math.sqrt(5.0))
            angle = index * golden_angle

            h = (
                1.0
                - 2.0 * ((index + 0.5) / total)
            )

            radial = math.sqrt(
                max(0.0, 1.0 - h * h)
            )

            jitter = hash_float(
                node_id,
                0.90,
                1.10
            )

            dx = (
                radius
                * radial
                * math.cos(angle)
                * jitter
            )

            dy = (
                radius
                * radial
                * math.sin(angle)
                * jitter
            )

            dz = (
                radius
                * h
                * 0.75
            )

            posiciones[node_id] = (
                px + dx,
                py + dy,
                pz + dz
            )

            pendientes.remove(node_id)
            progreso = True

        if not progreso:
            break

    for i, node_id in enumerate(sorted(pendientes)):
        angle = 2 * math.pi * i / max(len(pendientes), 1)

        posiciones[node_id] = (
            13 * math.cos(angle),
            13 * math.sin(angle),
            2 * math.sin(angle * 3)
        )

    return posiciones


def construir_datos(nodos, enlaces, posiciones):
    node_ids = list(nodos.keys())

    index_map = {
        node_id: index
        for index, node_id in enumerate(node_ids)
    }

    total_archivos = sum(
        1
        for node_id in node_ids
        if nodos[node_id]["type"] == "file"
    )

    mostrar_archivos = (
        total_archivos <= MAX_ARCHIVOS_CON_ETIQUETA
    )

    nodes = []

    for node_id in node_ids:
        x, y, z = posiciones[node_id]

        info = nodos[node_id]
        tipo = info["type"]
        depth = profundidad(node_id)

        if tipo == "folder":
            color = "#48eeff"

            if depth == 0:
                size = 1.25
                label_size = 26
            elif depth == 1:
                size = 0.95
                label_size = 20
            else:
                size = 0.72
                label_size = 15

            show_label = True

        else:
            color = color_extension(node_id)
            size = 0.38
            label_size = 10
            show_label = mostrar_archivos

        nodes.append(
            {
                "id": node_id,
                "name": info["name"],
                "type": tipo,
                "depth": depth,
                "x": round(x, 5),
                "y": round(y, 5),
                "z": round(z, 5),
                "color": color,
                "size": size,
                "labelSize": label_size,
                "showLabel": show_label
            }
        )

    links = []

    for source, target in enlaces:
        if (
            source not in index_map
            or target not in index_map
        ):
            continue

        links.append(
            {
                "source": index_map[source],
                "target": index_map[target]
            }
        )

    return {
        "nodes": nodes,
        "links": links
    }


def generar_html(graph_data):
    graph_json = json.dumps(
        graph_data,
        ensure_ascii=False
    )

    html = """
<!DOCTYPE html>
<html lang="es">

<head>

<meta charset="UTF-8">

<meta
    name="viewport"
    content="width=device-width, initial-scale=1.0"
>

<title>Neural Project Graph</title>

<style>

html,
body {
    margin: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;

    background:
        radial-gradient(
            circle at center,
            #071520 0%,
            #02090f 48%,
            #000205 100%
        );
}

#scene {
    position: fixed;
    inset: 0;
}

canvas {
    display: block;
}

#tooltip {
    position: fixed;
    display: none;

    pointer-events: none;

    padding: 8px 11px;

    border:
        1px solid
        rgba(70, 235, 255, 0.36);

    border-radius: 6px;

    background:
        rgba(1, 11, 18, 0.92);

    color: #dffcff;

    font-family:
        Consolas,
        monospace;

    font-size: 11px;

    line-height: 1.45;

    box-shadow:
        0 0 18px
        rgba(0, 210, 255, 0.10);

    backdrop-filter:
        blur(8px);

    z-index: 20;
}

#tooltip strong {
    color: #72f5ff;
}

</style>

</head>

<body>

<div id="scene"></div>

<div id="tooltip"></div>

<script type="module">

const THREE =
    await import(
        "https://cdn.jsdelivr.net/npm/three@0.180.0/+esm"
    );

const orbitModule =
    await import(
        "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/controls/OrbitControls.js/+esm"
    );

const OrbitControls =
    orbitModule.OrbitControls;

const graphData =
    __GRAPH_DATA__;

const container =
    document.getElementById("scene");

const tooltip =
    document.getElementById("tooltip");


const scene =
    new THREE.Scene();


scene.fog =
    new THREE.FogExp2(
        0x01050a,
        0.011
    );


const camera =
    new THREE.PerspectiveCamera(
        55,
        window.innerWidth /
        window.innerHeight,
        0.1,
        500
    );


camera.position.set(
    25,
    20,
    17
);


const renderer =
    new THREE.WebGLRenderer(
        {
            antialias: true,
            alpha: true,
            powerPreference:
                "high-performance"
        }
    );


renderer.setPixelRatio(
    Math.min(
        window.devicePixelRatio,
        1.3
    )
);


renderer.setSize(
    window.innerWidth,
    window.innerHeight
);


renderer.setClearColor(
    0x000000,
    0
);


container.appendChild(
    renderer.domElement
);


const controls =
    new OrbitControls(
        camera,
        renderer.domElement
    );


controls.enableDamping = true;

controls.dampingFactor = 0.055;

controls.rotateSpeed = 0.55;

controls.zoomSpeed = 0.75;

controls.panSpeed = 0.55;

controls.minDistance = 4;

controls.maxDistance = 100;

controls.autoRotate = true;

controls.autoRotateSpeed = 0.18;


let resumeTimer = null;


controls.addEventListener(
    "start",
    () => {

        controls.autoRotate = false;

        if (resumeTimer) {
            clearTimeout(
                resumeTimer
            );
        }
    }
);


controls.addEventListener(
    "end",
    () => {

        resumeTimer =
            setTimeout(
                () => {
                    controls.autoRotate = true;
                },
                2200
            );
    }
);


const positions =
    new Float32Array(
        graphData.nodes.length * 3
    );


const colors =
    new Float32Array(
        graphData.nodes.length * 3
    );


const colorObject =
    new THREE.Color();


graphData.nodes.forEach(
    (node, index) => {

        const p =
            index * 3;

        positions[p] =
            node.x;

        positions[p + 1] =
            node.y;

        positions[p + 2] =
            node.z;

        colorObject.set(
            node.color
        );

        colors[p] =
            colorObject.r;

        colors[p + 1] =
            colorObject.g;

        colors[p + 2] =
            colorObject.b;
    }
);


const nodeGeometry =
    new THREE.BufferGeometry();


nodeGeometry.setAttribute(
    "position",
    new THREE.BufferAttribute(
        positions,
        3
    )
);


nodeGeometry.setAttribute(
    "color",
    new THREE.BufferAttribute(
        colors,
        3
    )
);


const glowMaterial =
    new THREE.PointsMaterial(
        {
            size: 1.45,
            vertexColors: true,
            transparent: true,
            opacity: 0.08,
            depthWrite: false,
            blending:
                THREE.AdditiveBlending,
            sizeAttenuation: true
        }
    );


const coreMaterial =
    new THREE.PointsMaterial(
        {
            size: 0.34,
            vertexColors: true,
            transparent: true,
            opacity: 0.98,
            depthWrite: false,
            blending:
                THREE.AdditiveBlending,
            sizeAttenuation: true
        }
    );


const glowPoints =
    new THREE.Points(
        nodeGeometry,
        glowMaterial
    );


const corePoints =
    new THREE.Points(
        nodeGeometry,
        coreMaterial
    );


scene.add(
    glowPoints
);


scene.add(
    corePoints
);


const linePositions =
    new Float32Array(
        graphData.links.length * 6
    );


graphData.links.forEach(
    (link, index) => {

        const source =
            graphData.nodes[
                link.source
            ];

        const target =
            graphData.nodes[
                link.target
            ];

        const p =
            index * 6;

        linePositions[p] =
            source.x;

        linePositions[p + 1] =
            source.y;

        linePositions[p + 2] =
            source.z;

        linePositions[p + 3] =
            target.x;

        linePositions[p + 4] =
            target.y;

        linePositions[p + 5] =
            target.z;
    }
);


const lineGeometry =
    new THREE.BufferGeometry();


lineGeometry.setAttribute(
    "position",
    new THREE.BufferAttribute(
        linePositions,
        3
    )
);


const lineMaterial =
    new THREE.LineBasicMaterial(
        {
            color: 0x28dfff,
            transparent: true,
            opacity: 0.13,
            depthWrite: false,
            blending:
                THREE.AdditiveBlending
        }
    );


const lineSegments =
    new THREE.LineSegments(
        lineGeometry,
        lineMaterial
    );


scene.add(
    lineSegments
);


function createLabel(
    text,
    fontSize,
    color,
    opacity = 0.9
) {

    const scale = 3;

    const canvas =
        document.createElement(
            "canvas"
        );

    const ctx =
        canvas.getContext(
            "2d"
        );


    ctx.font =
        "600 "
        + fontSize * scale
        + "px Consolas";


    const metrics =
        ctx.measureText(
            text
        );


    const horizontalPadding =
        12 * scale;

    const width =
        Math.ceil(
            metrics.width
            + horizontalPadding * 2
        );

    const height =
        Math.ceil(
            fontSize
            * 1.65
            * scale
        );


    canvas.width =
        Math.max(
            64,
            width
        );

    canvas.height =
        Math.max(
            32,
            height
        );


    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );


    ctx.font =
        "600 "
        + fontSize * scale
        + "px Consolas";


    ctx.textAlign =
        "center";


    ctx.textBaseline =
        "middle";


    ctx.fillStyle =
        color;


    ctx.shadowColor =
        "rgba(0,220,255,0.65)";


    ctx.shadowBlur =
        fontSize
        * 0.42
        * scale;


    ctx.fillText(
        text,
        canvas.width / 2,
        canvas.height / 2
    );


    const texture =
        new THREE.CanvasTexture(
            canvas
        );


    texture.colorSpace =
        THREE.SRGBColorSpace;


    texture.minFilter =
        THREE.LinearFilter;


    texture.magFilter =
        THREE.LinearFilter;


    const material =
        new THREE.SpriteMaterial(
            {
                map: texture,
                transparent: true,
                opacity: opacity,
                depthWrite: false
            }
        );


    const sprite =
        new THREE.Sprite(
            material
        );


    const ratio =
        canvas.width
        / canvas.height;


    const heightWorld =
        fontSize * 0.036;


    sprite.scale.set(
        heightWorld * ratio,
        heightWorld,
        1
    );


    return sprite;
}


const labels =
    new THREE.Group();


scene.add(
    labels
);


graphData.nodes.forEach(
    node => {

        if (!node.showLabel) {
            return;
        }


        let labelColor;
        let offset;


        if (
            node.type === "folder"
            && node.depth === 0
        ) {

            labelColor =
                "#c9feff";

            offset =
                0.95;
        }

        else if (
            node.type === "folder"
        ) {

            labelColor =
                "#7ef6ff";

            offset =
                0.72;
        }

        else {

            labelColor =
                "#a9eefa";

            offset =
                0.46;
        }


        const label =
            createLabel(
                node.name,
                node.labelSize,
                labelColor,
                node.type === "folder"
                    ? 0.92
                    : 0.70
            );


        label.position.set(
            node.x,
            node.y + offset,
            node.z
        );


        labels.add(
            label
        );
    }
);


const coreGroup =
    new THREE.Group();


scene.add(
    coreGroup
);


const coreOuter =
    new THREE.Mesh(
        new THREE.IcosahedronGeometry(
            1.05,
            2
        ),
        new THREE.MeshBasicMaterial(
            {
                color: 0x00dfff,
                wireframe: true,
                transparent: true,
                opacity: 0.10,
                blending:
                    THREE.AdditiveBlending
            }
        )
    );


const coreInner =
    new THREE.Mesh(
        new THREE.IcosahedronGeometry(
            0.30,
            2
        ),
        new THREE.MeshBasicMaterial(
            {
                color: 0xc9ffff,
                transparent: true,
                opacity: 0.94,
                blending:
                    THREE.AdditiveBlending
            }
        )
    );


coreGroup.add(
    coreOuter
);


coreGroup.add(
    coreInner
);


const starCount = 150;


const starPositions =
    new Float32Array(
        starCount * 3
    );


for (
    let i = 0;
    i < starCount;
    i++
) {

    const radius =
        28
        + Math.random() * 44;

    const theta =
        Math.random()
        * Math.PI
        * 2;

    const phi =
        Math.acos(
            2 * Math.random() - 1
        );

    const p =
        i * 3;

    starPositions[p] =
        radius
        * Math.sin(phi)
        * Math.cos(theta);

    starPositions[p + 1] =
        radius
        * Math.sin(phi)
        * Math.sin(theta);

    starPositions[p + 2] =
        radius
        * Math.cos(phi);
}


const starGeometry =
    new THREE.BufferGeometry();


starGeometry.setAttribute(
    "position",
    new THREE.BufferAttribute(
        starPositions,
        3
    )
);


const starMaterial =
    new THREE.PointsMaterial(
        {
            color: 0x42cfff,
            size: 0.045,
            transparent: true,
            opacity: 0.16,
            depthWrite: false
        }
    );


const stars =
    new THREE.Points(
        starGeometry,
        starMaterial
    );


scene.add(
    stars
);


const raycaster =
    new THREE.Raycaster();


raycaster.params.Points.threshold =
    0.65;


const pointer =
    new THREE.Vector2(
        999,
        999
    );


renderer.domElement.addEventListener(
    "pointermove",
    event => {

        const rect =
            renderer.domElement
            .getBoundingClientRect();


        pointer.x =
            (
                (
                    event.clientX
                    - rect.left
                )
                / rect.width
            ) * 2 - 1;


        pointer.y =
            -(
                (
                    event.clientY
                    - rect.top
                )
                / rect.height
            ) * 2 + 1;


        raycaster.setFromCamera(
            pointer,
            camera
        );


        const hits =
            raycaster.intersectObject(
                corePoints
            );


        if (
            hits.length > 0
            && hits[0].index !== undefined
        ) {

            const node =
                graphData.nodes[
                    hits[0].index
                ];


            tooltip.innerHTML =
                "<strong>"
                + node.name
                + "</strong>"
                + "<br>Tipo: "
                + node.type
                + "<br>"
                + node.id;


            tooltip.style.display =
                "block";


            tooltip.style.left =
                (
                    event.clientX
                    + 14
                )
                + "px";


            tooltip.style.top =
                (
                    event.clientY
                    + 14
                )
                + "px";


            renderer.domElement.style.cursor =
                "pointer";
        }

        else {

            tooltip.style.display =
                "none";


            renderer.domElement.style.cursor =
                "grab";
        }
    }
);


renderer.domElement.addEventListener(
    "pointerleave",
    () => {

        tooltip.style.display =
            "none";
    }
);


const clock =
    new THREE.Clock();


function animate() {

    requestAnimationFrame(
        animate
    );


    const t =
        clock.getElapsedTime();


    const pulse =
        0.5
        + 0.5
        * Math.sin(
            t * 1.25
        );


    const secondary =
        0.5
        + 0.5
        * Math.sin(
            t * 0.61
            + 1.7
        );


    glowMaterial.opacity =
        0.045
        + pulse * 0.065;


    glowMaterial.size =
        1.20
        + pulse * 0.40;


    coreMaterial.size =
        0.31
        + secondary * 0.055;


    lineMaterial.opacity =
        0.085
        + pulse * 0.055;


    coreOuter.material.opacity =
        0.055
        + pulse * 0.115;


    coreOuter.scale.setScalar(
        0.93
        + pulse * 0.15
    );


    coreInner.scale.setScalar(
        0.91
        + secondary * 0.18
    );


    coreOuter.rotation.x +=
        0.0014;


    coreOuter.rotation.y -=
        0.0011;


    stars.rotation.y +=
        0.000018;


    controls.update();


    renderer.render(
        scene,
        camera
    );
}


animate();


window.addEventListener(
    "resize",
    () => {

        camera.aspect =
            window.innerWidth
            / window.innerHeight;


        camera.updateProjectionMatrix();


        renderer.setSize(
            window.innerWidth,
            window.innerHeight
        );
    }
);

</script>

</body>

</html>
"""

    html = html.replace(
        "__GRAPH_DATA__",
        graph_json
    )

    with open(
        OUTPUT_HTML,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(html)


def main():
    nodos, enlaces = explorar_carpeta(RAIZ)

    if not nodos:
        print("No se encontraron archivos para graficar en:")
        print(RAIZ)
        raise SystemExit

    posiciones = generar_posiciones(
        nodos
    )

    graph_data = construir_datos(
        nodos,
        enlaces,
        posiciones
    )

    generar_html(
        graph_data
    )

    total_archivos = sum(
        1
        for node in graph_data["nodes"]
        if node["type"] == "file"
    )

    print()
    print("Grafo 3D generado:")
    print(os.path.abspath(OUTPUT_HTML))
    print()
    print(
        f"Nodos: {len(graph_data['nodes'])}"
    )
    print(
        f"Conexiones: {len(graph_data['links'])}"
    )
    print(
        f"Archivos: {total_archivos}"
    )

    if total_archivos <= MAX_ARCHIVOS_CON_ETIQUETA:
        print(
            "Etiquetas de archivos: visibles"
        )
    else:
        print(
            "Etiquetas de archivos: solo hover"
        )


if __name__ == "__main__":
    main()