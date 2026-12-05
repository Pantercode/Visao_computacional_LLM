// Animação 3D da tela de abertura: faixas metálicas azuis girando em volta de uma esfera,
// como um giroscópio. Para de renderizar (e libera a GPU) quando a câmera é ativada.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

const canvas = document.getElementById("hero3d");
const intro = document.getElementById("intro");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

if (canvas && intro) {
  try {
    run();
  } catch (err) {
    console.warn("Animação 3D indisponível:", err);
    canvas.remove();
  }
}

/**
 * Monta a cena: renderizador com tone mapping, ambiente de reflexos (RoomEnvironment),
 * luzes azuis, esfera + 6 faixas em pivôs com eixos próprios, e bloom para o brilho.
 */
function run() {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#04070d");
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
  camera.position.set(0, 0.25, 7.2);

  // Luzes coloridas para dar o brilho azul nas bordas das faixas.
  const key = new THREE.PointLight("#7cc8ff", 60, 30);
  key.position.set(3, 3, 4);
  const rim = new THREE.PointLight("#2b5cff", 80, 30);
  rim.position.set(-4, -2, 2);
  const core = new THREE.PointLight("#bfe6ff", 25, 8);
  scene.add(key, rim, core, new THREE.AmbientLight("#0a1830", 1));

  // Uma faixa = cilindro aberto (sem tampas) e fino, com material metálico e verniz.
  const band = (radius, width, color) =>
    new THREE.Mesh(
      new THREE.CylinderGeometry(radius, radius, width, 160, 1, true),
      new THREE.MeshPhysicalMaterial({
        color,
        metalness: 0.85,
        roughness: 0.18,
        clearcoat: 1,
        clearcoatRoughness: 0.08,
        iridescence: 0.35,
        side: THREE.DoubleSide,
        emissive: new THREE.Color("#0b2a66"),
        emissiveIntensity: 0.35,
      }),
    );

  // Esfera central e o disco que a atravessa.
  const gyro = new THREE.Group();
  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.62, 96, 96),
    new THREE.MeshPhysicalMaterial({
      color: "#9fd4ff",
      metalness: 0.3,
      roughness: 0.05,
      transmission: 0.6,
      thickness: 1,
      clearcoat: 1,
      emissive: new THREE.Color("#3b82f6"),
      emissiveIntensity: 0.6,
    }),
  );
  const disc = band(0.95, 0.12, "#5aa7ff");
  gyro.add(sphere, disc);

  // Faixas: raio, largura, cor, eixo de giro e velocidade.
  const specs = [
    [1.25, 0.16, "#6fb6ff", [1, 0.2, 0], 0.55],
    [1.6, 0.2, "#3f8cff", [0.2, 1, 0.3], -0.42],
    [2.05, 0.22, "#2f6bff", [0.7, 0.1, 1], 0.33],
    [2.6, 0.3, "#4f9dff", [0.1, 0.6, 1], -0.26],
    [3.4, 0.42, "#2a5cf0", [1, 0.4, 0.2], 0.18],
    [4.6, 0.6, "#1f47c9", [0.3, 1, 0.6], -0.12],
  ];
  const rings = specs.map(([r, w, color, axis, speed], i) => {
    const mesh = band(r, w, color);
    const pivot = new THREE.Group();
    pivot.rotation.set(i * 0.7, i * 1.3, i * 0.4);
    pivot.add(mesh);
    gyro.add(pivot);
    return { pivot, axis: new THREE.Vector3(...axis).normalize(), speed };
  });
  scene.add(gyro);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.85, 0.6, 0.72);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // A cena fica à direita no desktop (o texto fica à esquerda) e centralizada no celular.
  function resize() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    composer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    gyro.position.x = w > 720 ? 1.9 : 0;
    // Tela em pé (celular): afasta a câmera para os anéis caberem na largura.
    camera.position.z = camera.aspect < 1 ? 7.2 / Math.max(camera.aspect, 0.55) : 7.2;
    gyro.position.y = camera.aspect < 1 ? 0.9 : 0;
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  // Paralaxe: o giroscópio inclina levemente na direção do mouse.
  let pointerX = 0;
  let pointerY = 0;
  intro.addEventListener("pointermove", (e) => {
    const r = intro.getBoundingClientRect();
    pointerX = ((e.clientX - r.left) / r.width - 0.5) * 2;
    pointerY = ((e.clientY - r.top) / r.height - 0.5) * 2;
  });

  // Loop de animação. Com "reduzir movimento" do sistema, gira bem mais devagar.
  const timer = new THREE.Timer();
  let raf = 0;
  function frame(timestamp) {
    if (intro.classList.contains("hidden")) return dispose();
    timer.update(timestamp);
    const dt = Math.min(timer.getDelta(), 0.05);
    const t = timer.getElapsed();
    const pace = reduceMotion ? 0.15 : 1;
    for (const ring of rings) ring.pivot.rotateOnAxis(ring.axis, ring.speed * dt * pace);
    disc.rotation.z = Math.sin(t * 0.6) * 0.25;
    sphere.scale.setScalar(1 + Math.sin(t * 1.6) * 0.02);
    core.intensity = 22 + Math.sin(t * 1.6) * 6;
    gyro.rotation.y += (pointerX * 0.35 - gyro.rotation.y) * 0.04;
    gyro.rotation.x += (pointerY * 0.2 - gyro.rotation.x) * 0.04;
    composer.render();
    raf = requestAnimationFrame(frame);
  }
  raf = requestAnimationFrame(frame);

  // Libera geometrias, materiais e o contexto WebGL: a GPU fica livre para o MediaPipe.
  function dispose() {
    cancelAnimationFrame(raf);
    scene.traverse((o) => {
      o.geometry?.dispose();
      o.material?.dispose();
    });
    composer.dispose();
    pmrem.dispose();
    renderer.dispose();
    canvas.remove();
  }
}
