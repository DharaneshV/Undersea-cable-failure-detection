import React, { useMemo, useRef } from "react";
import * as THREE from "three";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls, Html, Text, Sparkles } from "@react-three/drei";

// --- Configuration ---
const CABLE_COLOR = "#ffb703";
const PULSE_COLOR = "#00e5ff";
const FAULT_COLOR = "#ff3030";
const WORLD_SCALE = 40; // Total world units for the scene width

// --- Cable Curve Generator ---
function createCableCurve() {
  const points = [
    new THREE.Vector3(-20, 0.15, 0),
    new THREE.Vector3(-15, -0.5, -1.5),
    new THREE.Vector3(-10, -1.5, 1.4),
    new THREE.Vector3(-5, -2.5, -1.2),
    new THREE.Vector3(0, -2.0, 1.8),
    new THREE.Vector3(5, -3.5, -1.3),
    new THREE.Vector3(10, -2.5, 1.5),
    new THREE.Vector3(15, -1.0, -0.8),
    new THREE.Vector3(20, 0.1, 0),
  ];
  return new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.5);
}

const curve = createCableCurve();
const cableStart = curve.getPointAt(0);
const cableEnd = curve.getPointAt(1);

// --- Cable Geometry ---
function Cable() {
  const geometry = useMemo(() => new THREE.TubeGeometry(curve, 300, 0.12, 12, false), []);
  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial color={CABLE_COLOR} roughness={0.45} metalness={0.25} emissive={CABLE_COLOR} emissiveIntensity={0.12} />
    </mesh>
  );
}

// --- Cable Supports ---
function CableSupports() {
  const supports = useMemo(() => {
    const result = [];
    const count = 8;
    for (let i = 1; i < count; i++) {
      const t = i / count;
      result.push({
        position: curve.getPointAt(t),
        rotation: curve.getTangentAt(t),
      });
    }
    return result;
  }, []);

  return (
    <group>
      {supports.map((support, index) => {
        // Create quaternion to align support base
        const quaternion = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), support.rotation);
        const euler = new THREE.Euler().setFromQuaternion(quaternion);

        return (
          <group key={index} position={support.position} rotation={euler}>
            {/* Left base */}
            <mesh position={[-0.25, -0.2, 0]}>
              <boxGeometry args={[0.3, 0.4, 0.4]} />
              <meshStandardMaterial color="#202b35" metalness={0.8} roughness={0.35} />
            </mesh>
            {/* Right base */}
            <mesh position={[0.25, -0.2, 0]}>
              <boxGeometry args={[0.3, 0.4, 0.4]} />
              <meshStandardMaterial color="#202b35" metalness={0.8} roughness={0.35} />
            </mesh>
            {/* Support beam */}
            <mesh position={[0, -0.05, 0]}>
              <boxGeometry args={[0.6, 0.1, 0.15]} />
              <meshStandardMaterial color="#7b8794" metalness={0.8} roughness={0.3} />
            </mesh>
          </group>
        );
      })}
    </group>
  );
}

// --- Distance Markers ---
function DistanceMarkers({ cableLengthKm }) {
  const markers = useMemo(() => {
    const result = [];
    const interval = Math.max(100, Math.floor(cableLengthKm / 5)); // e.g. every 500km
    for (let km = interval; km < cableLengthKm; km += interval) {
      const t = km / cableLengthKm;
      result.push({ km, position: curve.getPointAt(t) });
    }
    return result;
  }, [cableLengthKm]);

  return (
    <group>
      {markers.map((marker) => (
        <group key={marker.km} position={marker.position}>
          <mesh position={[0, 0.6, 0]}>
            <cylinderGeometry args={[0.02, 0.02, 1.2, 8]} />
            <meshBasicMaterial color="#ffffff" transparent opacity={0.5} />
          </mesh>
          <Text position={[0, 1.3, 0]} fontSize={0.3} color="#bbddff" anchorX="center" outlineWidth={0.02} outlineColor="#000">
            {marker.km.toFixed(0)} km
          </Text>
        </group>
      ))}
    </group>
  );
}

// --- Data Pulse ---
function DataPulse({ speed = 0.08, offset = 0 }) {
  const ref = useRef();
  useFrame((state) => {
    const time = state.clock.elapsedTime;
    const t = (time * speed + offset) % 1;
    if (ref.current) {
      ref.current.position.copy(curve.getPointAt(t));
      ref.current.scale.setScalar(1 + Math.sin(time * 8) * 0.2);
    }
  });

  return (
    <mesh ref={ref}>
      <sphereGeometry args={[0.18, 20, 20]} />
      <meshStandardMaterial color={PULSE_COLOR} emissive={PULSE_COLOR} emissiveIntensity={4} toneMapped={false} />
      <pointLight color={PULSE_COLOR} intensity={1} distance={3} />
    </mesh>
  );
}

// --- Fault Marker ---
function FaultMarker({ faultDistanceKm, cableLengthKm, faultType }) {
  const markerRef = useRef();
  const t = Math.min(Math.max(faultDistanceKm / cableLengthKm, 0), 1);
  const position = curve.getPointAt(t);

  useFrame((state) => {
    if (!markerRef.current) return;
    const time = state.clock.elapsedTime;
    markerRef.current.rotation.z = time * 1.5;
    markerRef.current.scale.setScalar(1 + Math.sin(time * 5) * 0.12);
  });

  return (
    <group position={position}>
      <mesh ref={markerRef}>
        <torusGeometry args={[0.4, 0.08, 16, 48]} />
        <meshStandardMaterial color={FAULT_COLOR} emissive={FAULT_COLOR} emissiveIntensity={5} toneMapped={false} />
      </mesh>
      <pointLight color={FAULT_COLOR} intensity={4} distance={6} />
      <Html position={[0, 1.5, 0]} center distanceFactor={10} zIndexRange={[100, 0]}>
        <div style={{
          width: "210px", padding: "14px 16px", background: "rgba(10, 15, 25, 0.95)",
          border: "1px solid #ff3030", borderRadius: "10px", color: "white",
          fontFamily: "Inter, Arial", boxShadow: "0 0 20px rgba(255,48,48,0.3)",
        }}>
          <div style={{ color: "#ff4040", fontWeight: 700, fontSize: "12px", marginBottom: "8px", letterSpacing: "1px" }}>
            ⚠ FAULT DETECTED
          </div>
          <div style={{ fontSize: "13px", marginBottom: "5px" }}>
            Type: <strong>{faultType}</strong>
          </div>
          <div style={{ fontSize: "13px" }}>
            Fault log: <strong>{faultDistanceKm.toFixed(1)} km</strong>
          </div>
        </div>
      </Html>
    </group>
  );
}

// --- Landing Station ---
function LandingStation({ position, label }) {
  return (
    <group position={position}>
      {/* Foundation */}
      <mesh position={[0, -0.2, 0]}>
        <boxGeometry args={[3, 0.4, 2.5]} />
        <meshStandardMaterial color="#475569" metalness={0.7} roughness={0.4} />
      </mesh>
      {/* Building */}
      <mesh position={[0, 0.9, 0]}>
        <boxGeometry args={[2, 1.8, 1.5]} />
        <meshStandardMaterial color="#dbeafe" metalness={0.25} roughness={0.4} />
      </mesh>
      {/* Glowing Window */}
      <mesh position={[0, 1.0, 0.76]}>
        <boxGeometry args={[1.5, 0.8, 0.05]} />
        <meshStandardMaterial color="#0ea5e9" emissive="#00d9ff" emissiveIntensity={2} toneMapped={false} />
      </mesh>
      {/* Antenna */}
      <mesh position={[0, 2.8, 0]}>
        <cylinderGeometry args={[0.04, 0.04, 2, 8]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.9} />
      </mesh>
      <mesh position={[0, 3.8, 0]}>
        <sphereGeometry args={[0.15, 16, 16]} />
        <meshStandardMaterial color="#00e5ff" emissive="#00e5ff" emissiveIntensity={5} />
      </mesh>
      {/* Label */}
      <Html position={[0, 4.5, 0]} center>
        <div style={{
          padding: "10px 16px", background: "rgba(5, 15, 25, 0.9)",
          border: "1px solid rgba(0,229,255,0.4)", borderRadius: "8px",
          color: "white", fontFamily: "Inter, Arial", minWidth: "130px", textAlign: "center"
        }}>
          <strong>{label}</strong>
          <div style={{ color: "#00e5a0", fontSize: "11px", marginTop: "4px" }}>● ONLINE</div>
        </div>
      </Html>
    </group>
  );
}

// --- Seabed Terrain ---
function Seabed() {
  const rocks = useMemo(() => {
    const result = [];
    let seed = 42;
    function random() {
      seed = (seed * 16807) % 2147483647;
      return seed / 2147483647;
    }
    for (let i = 0; i < 150; i++) {
      result.push({
        x: (random() - 0.5) * 50,
        z: (random() - 0.5) * 20,
        scale: 0.1 + random() * 0.6,
        rot: random() * Math.PI
      });
    }
    return result;
  }, []);

  return (
    <group>
      {/* Ocean floor */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -5, 0]}>
        <planeGeometry args={[60, 30, 32, 32]} />
        <meshStandardMaterial color="#0a1520" roughness={0.9} />
      </mesh>
      {/* Rocks */}
      {rocks.map((rock, index) => (
        <mesh key={index} position={[rock.x, -4.8, rock.z]} rotation={[0, rock.rot, 0]} scale={rock.scale}>
          <dodecahedronGeometry args={[1, 1]} />
          <meshStandardMaterial color="#1a2530" roughness={1} />
        </mesh>
      ))}
    </group>
  );
}

// --- Complete Scene ---
const UnderseaScene = ({ faults, cableLength }) => {
  const uniqueFaults = [];
  const seenTypes = new Set();
  for (const f of (faults ?? [])) {
    if (f.estimated_distance_m == null) continue;
    const key = f.fault_type ?? 'Unknown';
    if (!seenTypes.has(key) && f.fault_type !== 'Normal') {
      seenTypes.add(key);
      uniqueFaults.push(f);
    }
    if (uniqueFaults.length >= 5) break;
  }

  const cableLengthKm = (cableLength || 3800000) / 1000;

  return (
    <>
      <color attach="background" args={["#03101c"]} />
      <fogExp2 attach="fog" args={["#03101c", 0.02]} />
      <ambientLight intensity={0.5} color="#4488ff" />
      <directionalLight position={[-10, 15, 5]} intensity={1.5} color="#cceeff" />
      
      {/* Sea Snow */}
      <Sparkles count={300} scale={[50, 15, 15]} size={1.2} speed={0.1} opacity={0.3} color="#ffffff" />

      <Seabed />
      <Cable />
      <CableSupports />
      <DistanceMarkers cableLengthKm={cableLengthKm} />

      <DataPulse speed={0.05} offset={0} />
      <DataPulse speed={0.05} offset={0.33} />
      <DataPulse speed={0.05} offset={0.66} />

      <LandingStation position={cableStart} label="STATION A (West)" />
      <LandingStation position={cableEnd} label="STATION B (East)" />

      {uniqueFaults.map((f, i) => (
        <FaultMarker 
          key={i}
          cableLengthKm={cableLengthKm}
          faultDistanceKm={(parseFloat(f.estimated_distance_m ?? 0)) / 1000}
          faultType={(f.fault_type ?? 'Fault').replace(/_/g, ' ')}
        />
      ))}

      <OrbitControls enableDamping dampingFactor={0.05} minDistance={10} maxDistance={35} maxPolarAngle={Math.PI / 2 - 0.1} />
    </>
  );
};

// --- Exported Wrapper ---
export default function CableGraphic({ faults, cableLength = 3800000 }) {
  return (
    <div style={{ width: "100%", height: "400px", borderRadius: "10px", overflow: "hidden", background: "#03101c", border: "1px solid var(--glass-border)" }}>
      <Canvas camera={{ position: [0, 8, 20], fov: 45 }} dpr={[1, 2]}>
        <UnderseaScene faults={faults} cableLength={cableLength} />
      </Canvas>
    </div>
  );
}
