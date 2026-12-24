import { memo, useLayoutEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls, Sparkles } from '@react-three/drei';
import { Minus, Plus, Scan } from 'lucide-react';
import './CableGraphic.css';

const up = new THREE.Vector3(0, 1, 0);
const distance = new Intl.NumberFormat('en-US', { maximumFractionDigits: 3 });

function formatDistance(metres) {
  return metres >= 1000 ? distance.format(metres / 1000) + ' km' : distance.format(metres) + ' m';
}

// Compress the range from short test cables to ocean crossings in one overview.
function displaySpan(metres) {
  if (!metres) return 25;
  return THREE.MathUtils.clamp(15 + 4.6 * Math.log10(1 + metres / 300), 15, 36);
}

const FLOOR = -3.25;
const initialView = [0, 18, 36];
const initialAngle = Math.atan2(initialView[2], initialView[1]);

function lightFalloff() {
  const pixels = new Uint8Array(64 * 64 * 4);
  for (let i = 0; i < 64 * 64; i++) {
    const radius = Math.hypot(i % 64 - 31.5, Math.floor(i / 64) - 31.5) / 32;
    pixels.set([255, 255, 255, 255 * Math.max(0, 1 - radius) ** 3], i * 4);
  }
  const map = new THREE.DataTexture(pixels, 64, 64);
  map.magFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return map;
}

const haloMap = lightFalloff();

// Keep the cable in the sandy channel, with a gentle bend into each socket.
function createRoute(span) {
  const points = [];
  for (let i = 0; i <= 72; i++) {
    const t = i / 72;
    const x = (t - 0.5) * span;
    const bend = 2.2 * Math.sin(3 * Math.PI * t) - 1.9 * Math.sin(2 * Math.PI * t);
    const fromEnd = Math.min(t, 1 - t) * span;
    const z = bend * span / 30 * THREE.MathUtils.smootherstep(fromEnd, 1.3, span * 0.24 + 1.1);
    const lift = 1 - THREE.MathUtils.smoothstep(fromEnd, 1.5, 4.6);
    const height = 0.32 + lift * 0.43;
    points.push(new THREE.Vector3(x, FLOOR + height, z));
  }
  return new THREE.CatmullRomCurve3(points);
}

function Halo({ color, size, position }) {
  return (
    <sprite position={position} scale={[size, size, 1]}>
      <spriteMaterial color={color} map={haloMap} transparent toneMapped={false}
        depthWrite={false} blending={THREE.AdditiveBlending} />
    </sprite>
  );
}

function Terminal({ position, direction }) {
  return (
    <group position={position} rotation={[0, direction === 1 ? 0 : Math.PI, 0]}>
      <mesh position={[0, -0.74, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[7, 7]} />
        <meshBasicMaterial map={haloMap} transparent depthWrite={false} color="#001023" />
      </mesh>
      <mesh position={[0, -0.57, 0]} castShadow>
        <cylinderGeometry args={[1.21, 1.42, 0.38, 12]} />
        <meshStandardMaterial color="#233340" metalness={0.4} />
      </mesh>
      <mesh position={[0, -0.3, 0]} castShadow>
        <cylinderGeometry args={[1.18, 1.23, 0.2, 48]} />
        <meshStandardMaterial color="#a0baca" metalness={0.38} />
      </mesh>
      <mesh position={[0, 0.19, 0]} castShadow>
        <cylinderGeometry args={[0.94, 0.96, 0.8, 48]} />
        <meshStandardMaterial color="#193447" metalness={0.35} roughness={0.35} />
      </mesh>
      <mesh position={[0, 0.36, 0]}>
        <cylinderGeometry args={[0.98, 0.98, 0.12, 48]} />
        <meshBasicMaterial color="#52fbff" toneMapped={false} />
      </mesh>
      <mesh position={[0, 0.69, 0]} castShadow>
        <cylinderGeometry args={[0.83, 1.03, 0.29, 48]} />
        <meshStandardMaterial color="#d1e3e9" metalness={0.33} roughness={0.3} />
      </mesh>
      <mesh position={[0, 0.86, 0]}>
        <cylinderGeometry args={[0.66, 0.71, 0.08, 40]} />
        <meshStandardMaterial color="#162c3c" />
      </mesh>
      <mesh position={[0, 0.9, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <torusGeometry args={[0.51, 0.047, 8, 40]} />
        <meshBasicMaterial color="#9cffff" toneMapped={false} />
      </mesh>
      <mesh position={[0, 0.94, 0]}>
        <sphereGeometry args={[0.29, 24, 12, 0, Math.PI * 2, 0, Math.PI / 2]} />
        <meshBasicMaterial color="#dfffff" />
      </mesh>
      <mesh position={[1.13, 0, 0]} rotation={[0, 0, Math.PI / 2]} castShadow>
        <cylinderGeometry args={[0.39, 0.28, 0.88, 24]} />
        <meshStandardMaterial color="#7196ab" metalness={0.5} />
      </mesh>
      <mesh position={[1.51, 0, 0]} rotation={[0, 0, Math.PI / 2]} castShadow>
        <cylinderGeometry args={[0.32, 0.32, 0.18, 24]} />
        <meshStandardMaterial color="#142c39" />
      </mesh>
      <Halo size={3.8} position={[0, 1.29, 0.12]} color="#00efff" />
      <Halo size={3} position={[0, 0.36, direction * 0.99]} color="#18deff" />
    </group>
  );
}

function Coupling({ curve, fraction }) {
  const rotation = new THREE.Quaternion().setFromUnitVectors(up, curve.getTangentAt(fraction));
  return (
    <group position={curve.getPointAt(fraction)} quaternion={rotation}>
      <mesh castShadow>
        <cylinderGeometry args={[0.27, 0.27, 1.18, 24]} />
        <meshStandardMaterial color="#283844" metalness={0.45} roughness={0.28} />
      </mesh>
      <mesh castShadow>
        <cylinderGeometry args={[0.3, 0.3, 0.62, 24]} />
        <meshStandardMaterial color="#a5bfce" metalness={0.36} roughness={0.23} />
      </mesh>
      {[-0.41, 0.41].map(y => (
        <mesh key={y} position={[0, y, 0]}>
          <cylinderGeometry args={[0.28, 0.28, 0.075, 20]} />
          <meshBasicMaterial color="#71efff" toneMapped={false} />
        </mesh>
      ))}
    </group>
  );
}

function Signal({ curve, offset }) {
  const pulse = useRef();
  useFrame(({ clock }) => {
    const t = (clock.elapsedTime * 3.4 / curve.getLength() + offset) % 1;
    curve.getPointAt(t, pulse.current.position);
    pulse.current.quaternion.setFromUnitVectors(up, curve.getTangentAt(t));
  });
  return (
    <group ref={pulse}>
      <mesh scale={[1, 2.2, 1]}>
        <sphereGeometry args={[0.23, 16, 12]} />
        <meshBasicMaterial color="#f0ffff" />
      </mesh>
      <Halo size={2.5} color="#51faff" />
    </group>
  );
}

function Fault({ position }) {
  return (
    <group position={position}>
      <mesh>
        <sphereGeometry args={[0.39, 24, 16]} />
        <meshBasicMaterial color="#ff2138" />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]}>
        <torusGeometry args={[0.97, 0.068, 10, 48]} />
        <meshBasicMaterial color="#ff4257" />
      </mesh>
      <Halo size={3.9} color="#ff3020" />
    </group>
  );
}

function placedFaults(faults, length) {
  const markers = [];
  for (const fault of faults) {
    const metres = fault.estimated_distance_m;
    if (!length || !Number.isFinite(metres) || metres < 0 || metres > length || fault.fault_type === 'Normal') continue;
    if (markers.some(item => item.estimated_distance_m === metres)) continue;
    markers.push(fault);
    if (markers.length === 5) break;
  }
  return markers;
}

// Keep text in the dashboard DOM so it stays crisp at every camera zoom.
function positionLabel(element, point, scaleX, camera, size) {
  if (!element) return;
  const projected = point.clone();
  projected.x *= scaleX;
  projected.project(camera);
  const x = (projected.x + 1) * size.width / 2;
  const y = (1 - projected.y) * size.height / 2;
  element.classList.toggle('near-ruler', y > size.height - 135);
  element.style.transform = `translate3d(${x}px, ${y}px, 0)`;
}

function Route({ length, markers, playing, stationA, stationB, faultLabel }) {
  const span = displaySpan(length);
  const curve = useMemo(() => createRoute(span), [span]);
  const line = useRef();
  const width = useRef(span);
  const sections = Math.max(3, Math.round(span / 7));
  const start = curve.getPointAt(0);
  const end = curve.getPointAt(1);
  const positions = markers.map(fault => curve.getPointAt(fault.estimated_distance_m / length));

  useFrame(({ camera, size, invalidate }, delta) => {
    // Keep the route and its annotations together through interrupted transitions.
    width.current = THREE.MathUtils.damp(width.current, span, 7, Math.min(delta, 0.05));
    if (Math.abs(width.current - span) > 0.005) invalidate();
    else width.current = span;
    line.current.scale.x = width.current / span;
    positionLabel(stationA.current, start, line.current.scale.x, camera, size);
    positionLabel(stationB.current, end, line.current.scale.x, camera, size);
    if (positions.length) positionLabel(faultLabel.current, positions[0], line.current.scale.x, camera, size);
  });

  return (
    <group ref={line}>
      <mesh castShadow receiveShadow>
        <tubeGeometry args={[curve, 220, 0.185, 24, false]} />
        <meshStandardMaterial color="#ff8010" roughness={0.32} metalness={0.12} />
      </mesh>
      {Array.from({ length: sections - 1 }, (_, i) => (
        <Coupling key={i} curve={curve} fraction={(i + 1) / sections} />
      ))}
      {playing && [0, 0.33, 0.66].map(offset => <Signal key={offset} curve={curve} offset={offset} />)}
      <Terminal position={start} direction={1} />
      <Terminal position={end} direction={-1} />
      {positions.map((point, i) => <Fault key={markers[i].estimated_distance_m} position={point} />)}
    </group>
  );
}

function setZoom(orbit, zoom) {
  orbit.object.zoom = THREE.MathUtils.clamp(zoom, orbit.minZoom, orbit.maxZoom);
  orbit.object.updateProjectionMatrix();
  orbit.dispatchEvent({ type: 'change' });
}

function CameraControls({ controls, dataset, backdrop }) {
  const size = useThree(state => state.size);
  const zoom = Math.min(size.width / 42, size.height / 19);
  useLayoutEffect(() => {
    const orbit = controls.current;
    if (!orbit) return;
    orbit.reset();
    setZoom(orbit, zoom);
    orbit.saveState();
  }, [controls, dataset, zoom]);

  // Shift the framing toward the seabed on zoom. The distant reef moves
  // more slowly than the foreground hardware as the inspection angle changes.
  useFrame(({ camera }) => {
    const orbit = controls.current;
    if (!orbit || !backdrop.current) return;
    const yaw = orbit.getAzimuthalAngle();
    const tilt = initialAngle - orbit.getPolarAngle();
    const offset = -FLOOR * (camera.zoom - zoom) * Math.sin(orbit.getPolarAngle())
      + Math.abs(yaw) * zoom * 1.7;
    if (!camera.view || camera.view.offsetY !== offset ||
        camera.view.width !== size.width || camera.view.height !== size.height) {
      camera.setViewOffset(size.width, size.height, 0, offset, size.width, size.height);
    }
    const scale = 1 + Math.abs(yaw) * 0.32 + Math.abs(tilt) * 1.6 +
      Math.max(0, camera.zoom / zoom - 1) * 0.42;
    backdrop.current.style.setProperty('transform',
      `translate(${yaw * 12}%, ${-tilt * 45}%) scale(${scale})`);
  }, -0.5);

  return (
    <OrbitControls ref={controls} enableDamping enablePan={false}
      minPolarAngle={0.75} maxPolarAngle={1.32} minAzimuthAngle={-0.32} maxAzimuthAngle={0.32}
      minZoom={zoom * 0.8} maxZoom={zoom * 3.5} />
  );
}

function CableGraphic({ faults, cableLength, source, dataset, playing }) {
  const controls = useRef();
  const backdrop = useRef();
  const stationA = useRef();
  const stationB = useRef();
  const faultLabel = useRef();
  const length = Number.isFinite(cableLength) && cableLength > 0 ? cableLength : null;
  const markers = placedFaults(faults, length);
  const description = { simulated: 'Simulated route', testbed: 'Optical testbed' }[source] ?? 'Cable route';
  const zoomBy = factor => {
    const orbit = controls.current;
    if (!orbit) return;
    setZoom(orbit, orbit.object.zoom * factor);
  };

  return (
    <section className="cable-scene" aria-label="Interactive 3D cable route">
      <div className="route-backdrop" ref={backdrop} />
      <Canvas orthographic shadows frameloop={playing ? 'always' : 'demand'}
              camera={{ position: initialView, near: 0.1, far: 160 }}
              dpr={[1, 1.75]} gl={{ antialias: true, alpha: true }}>
        <hemisphereLight args={['#bfeaff', '#286688', 1.65]} />
        <directionalLight position={[5, 22, -10]} intensity={3.5} color="#f0ffff"
          castShadow shadow-mapSize={[2048, 1024]} shadow-radius={3}
          shadow-camera-left={-22} shadow-camera-right={22}
          shadow-camera-top={12} shadow-camera-bottom={-12} shadow-normalBias={0.02} />
        <directionalLight position={[-12, 7, 18]} intensity={1.1} color="#b4eaff" />
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, FLOOR, 0]} receiveShadow>
          <planeGeometry args={[100, 100]} />
          <shadowMaterial transparent opacity={0.55} color="#001128" />
        </mesh>
        <Sparkles count={180} size={1.6} speed={0.2} scale={[42, 13, 16]} opacity={0.36} color="#d9ffff" />
        <Route length={length} markers={markers} playing={playing}
               stationA={stationA} stationB={stationB} faultLabel={faultLabel} />
        <CameraControls controls={controls} dataset={dataset} backdrop={backdrop} />
      </Canvas>
      <div className="route-anchor" ref={stationA}>
        <div className="route-station">Station A{length && <span>0 m</span>}</div>
      </div>
      <div className="route-anchor" ref={stationB}>
        <div className="route-station">Station B{length && <span>{formatDistance(length)}</span>}</div>
      </div>
      {markers.length > 0 && <div className="route-anchor" ref={faultLabel}>
        <div className="route-fault">
          {formatDistance(markers[0].estimated_distance_m)} from A
          <span>{markers[0].fault_type?.replaceAll('_', ' ')}</span>
        </div>
      </div>}
      <div className="route-title">
        {description}
        <strong>{length ? formatDistance(length) : 'Length unavailable'}</strong>
      </div>
      <div className="route-tools">
        <button aria-label="Zoom in" title="Zoom in" onClick={() => zoomBy(1.25)}><Plus size={17} /></button>
        <button aria-label="Zoom out" title="Zoom out" onClick={() => zoomBy(0.8)}><Minus size={17} /></button>
        <button aria-label="Reset 3D view" title="Reset 3D view" onClick={() => controls.current?.reset()}><Scan size={17} /></button>
      </div>
      {length && (
        <div className="route-ruler" aria-label="Distance from Station A"
             style={{ width: (100 * displaySpan(length) / 42) + '%' }}>
          {[0, 0.25, 0.5, 0.75, 1].map(t => <span key={t}>{formatDistance(length * t)}</span>)}
          {markers.map(f => (
            <i key={f.estimated_distance_m} style={{ left: (100 * f.estimated_distance_m / length) + '%' }}
               title={formatDistance(f.estimated_distance_m) + ' from Station A'} />
          ))}
        </div>
      )}
    </section>
  );
}

export default memo(CableGraphic);
