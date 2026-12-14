'use client';
/* eslint-disable @next/next/no-img-element */
import { useCallback, useEffect, useRef, useState } from 'react';
import { validPlaneAngles, type PlaneAngles } from './landmark-angles';

type Handedness = 'left' | 'right';
type FingerOrientation = 'toward_camera' | 'away_from_camera';
type CollectionDataset = 'original' | 'extension';
export type CameraSource = 'ncm' | 'webcam';
type Step = { id: string; label: string; title: string; view: string; instruction: string; variation: string; group: string; hand_mode: 'single' | 'both' | 'none'; training_use: 'hand_classifier' | 'context_only' | 'detector_only'; target: number; per_hand_target: number | null; per_orientation_target: number | null; allowed_orientations?: FingerOrientation[] };
type HandCounts = { left?: number; right?: number; both?: number; none?: number; unspecified?: number };
type OrientationCounts = { toward_camera?: number; away_from_camera?: number; none?: number; unspecified?: number };
type RecentSample = { sample_id: string; label: string; view: string; handedness: string; finger_orientation?: string; image_path: string };
type CollectedSample = RecentSample & { sample_ref: string; step_id: string; created_at_utc: string };
type Summary = { root: string; available: boolean; participants: string[]; participant_id: string | null; counts: Record<string, number>; counts_by_hand?: Record<string, HandCounts>; counts_by_hand_orientation?: Record<string, Partial<Record<Handedness | 'none' | 'unspecified', OrientationCounts>>>; total: number; plan: Step[]; recent: RecentSample[] };
type Snapshot = { token: string; image_url: string; frame_id: number; source?: CameraSource; prediction: string; reason: string; landmarks: number[][]; plane_angles?: Partial<PlaneAngles>; has_features: boolean; issues: string[] };
type Props = {
  api: string;
  active: boolean;
  connected: boolean;
  cameraSessionId: string | null;
  ready: boolean;
  streamRevision: number;
  liveLandmarks?: number[][];
  livePlaneAngles: PlaneAngles | null;
  cameraSource: CameraSource;
  webcamStream: MediaStream | null;
  captureWebcamFrame: () => Promise<Blob>;
  setCameraSource: (source: CameraSource) => void;
  toggleCamera: () => void;
};
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15],
  [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
const pretty = (value: string) => value.replaceAll('_', ' ');
const viewLabels: Record<string, string> = {
  front: 'Face the camera',
  yaw_left: 'Turn hand slightly left',
  yaw_right: 'Turn hand slightly right',
  pitch_toward: 'Tilt fingers toward camera',
  pitch_away: 'Tilt fingers away from camera',
  roll_left: 'Tilt wrist left',
  roll_right: 'Tilt wrist right',
  casual: 'Natural / casual',
  palm_side: 'Palm side',
  back_of_hand: 'Back of hand',
  background: 'Empty background',
  face_ear: 'Face and ear only',
  middle_finger: 'Middle finger only',
  ring_finger: 'Ring finger only',
  little_finger: 'Little finger only',
  relaxed_hand: 'Relaxed hand',
};
const viewLabel = (value: string) => viewLabels[value] ?? pretty(value).replace(/^./, letter => letter.toUpperCase());
const handLabel = (value: string) => value === 'both' ? 'Both hands' : value === 'left' || value === 'right' ? `${value} hand` : 'No hand';
const orientationLabels: Record<string, string> = {
  toward_camera: 'Fingers toward camera',
  away_from_camera: 'Fingers away from camera',
  none: 'No hand',
  unspecified: 'Angle not recorded',
};
const orientationLabel = (value?: string) => orientationLabels[value ?? 'unspecified'] ?? pretty(value ?? 'unspecified');
const allowedOrientations = (step: Step | undefined): FingerOrientation[] => step?.allowed_orientations?.length ? step.allowed_orientations : step?.label === 'fist' ? ['toward_camera'] : ['toward_camera', 'away_from_camera'];
const handCountsFor = (summary: Summary | null, step: Step | undefined) => ({
  left: step ? summary?.counts_by_hand?.[step.id]?.left ?? 0 : 0,
  right: step ? summary?.counts_by_hand?.[step.id]?.right ?? 0 : 0,
});
const orientationCountsFor = (summary: Summary | null, step: Step | undefined, hand: Handedness) => ({
  toward_camera: step ? summary?.counts_by_hand_orientation?.[step.id]?.[hand]?.toward_camera ?? 0 : 0,
  away_from_camera: step ? summary?.counts_by_hand_orientation?.[step.id]?.[hand]?.away_from_camera ?? 0 : 0,
});
const stepComplete = (summary: Summary, step: Step) => {
  if (step.per_orientation_target) {
    return (['right', 'left'] as Handedness[]).every(hand => {
      const orientations = orientationCountsFor(summary, step, hand);
      return allowedOrientations(step).every(orientation => orientations[orientation] >= step.per_orientation_target!);
    });
  }
  return (summary.counts[step.id] ?? 0) >= step.target;
};
const preferredCombination = (summary: Summary, step: Step | undefined): { hand: Handedness; orientation: FingerOrientation } => {
  if (!step?.per_orientation_target) return { hand: 'right', orientation: 'toward_camera' };
  for (const hand of ['right', 'left'] as Handedness[]) {
    const counts = orientationCountsFor(summary, step, hand);
    for (const orientation of allowedOrientations(step)) {
      if (counts[orientation] < step.per_orientation_target) return { hand, orientation };
    }
  }
  return { hand: 'right', orientation: 'toward_camera' };
};
const arrows: Record<string, string> = { left: '←', right: '→', up: '↑', down: '↓', open_palm: '✋', like: '👍', ok: '👌', fist: '✊', thumb_down: '👎', peace: '✌', rock: '🤘', no_gesture: '○', progress_bar_forward: '←', progress_bar_backward: '→', increase_brightness: '↑', decrease_brightness: '↓', mute_unmute: '🤙', stop_holder_movement: '■' };
type GestureGuide = { src?: string; symbol?: string; alt: string };
const gestureGuides: Record<string, GestureGuide> = {
  left: { src: '/gesture-guides/index-only.png', alt: 'Index finger pointing toward your left' },
  right: { src: '/gesture-guides/index-only.png', alt: 'Index finger pointing toward your right' },
  up: { src: '/gesture-guides/index-only.png', alt: 'Index finger pointing upward with all other fingers folded' },
  down: { src: '/gesture-guides/index-only.png', alt: 'Index finger pointing downward with all other fingers folded' },
  open_palm: { src: '/gesture-guides/open-palm.png', alt: 'Open palm with all five fingers visible, pointing up, left, or right' },
  like: { src: '/gesture-guides/thumbs-up.png', alt: 'Thumbs-up with the other four fingers folded' },
  ok: { src: '/gesture-guides/ok.png', alt: 'OK sign with thumb and index finger forming a circle' },
  fist: { symbol: '✊', alt: 'Closed fist with all four fingers folded into the palm and presented toward the camera at an allowed angle' },
  peace: { symbol: '✌', alt: 'Index and middle fingers extended as a V in any direction, with the thumb relaxed against the folded fingers' },
  rock: { symbol: '🤘', alt: 'Index and little finger extended; thumb may be folded or extended' },
  thumb_down: { src: '/gesture-guides/thumbs-up.png', alt: 'Thumb pointing downward with the other four fingers folded' },
};
const negativeGuides: Record<string, GestureGuide> = {
  background: { src: '/gesture-guides/empty-background-negative.png', alt: 'Empty camera view with no person or hand' },
  face_ear: { src: '/gesture-guides/face-ear-negative.png', alt: 'Face and ear visible while both hands stay out of view' },
  middle_finger: { src: '/gesture-guides/middle-finger-negative.png', alt: 'Only the middle finger raised; this is not a command' },
  ring_finger: { src: '/gesture-guides/ring-finger-negative.png', alt: 'Only the ring finger raised; this is not a command' },
  little_finger: { src: '/gesture-guides/little-finger-negative.png', alt: 'Only the little finger raised; this is not a command' },
  relaxed_hand: { src: '/gesture-guides/relaxed-hand-negative.png', alt: 'Relaxed loosely curled hand; this is not a command' },
  partial_fist: { symbol: '○', alt: 'Four fingers partly raised or bent; this is not a closed fist command' },
  downward_fist: { symbol: '✊', alt: 'Closed fist tilted below horizontal, toward either lower side; this is not a command' },
};
const negativeGroupSymbols: Record<string, string> = {
  'No hand': '○', 'Unrelated hand shapes': '✋', 'Near-command shapes': '◇', 'Resting Dorsal': '↘',
  'Resting Fist': '✊', 'Incidental pointing': '☝',
  'Occlusion and motion': '◐', 'Two hands': '✋',
};
const viewSymbols: Record<string, string> = {
  front: '◎', yaw_left: '↶', yaw_right: '↷', pitch_toward: '⇣', pitch_away: '⇡',
  roll_left: '↙', roll_right: '↘', casual: '〰',
};

const validLandmarks = (landmarks?: number[][]): landmarks is number[][] =>
  landmarks?.length === 21 && landmarks.every(point => point.length >= 2 && Number.isFinite(point[0]) && Number.isFinite(point[1]));

const isFormControl = (target: EventTarget | null) =>
  target instanceof Element && Boolean(target.closest('input, textarea, select, button, a, [contenteditable="true"], [role="button"]'));

function HandLandmarkPreview({ landmarks, angles, expectHand }: { landmarks?: number[][]; angles: PlaneAngles | null; expectHand: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hasLandmarks = validLandmarks(landmarks);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const width = Math.max(1, Math.round(canvas.clientWidth || 480));
    const height = Math.max(1, Math.round(canvas.clientHeight || width * .75));
    const pixelRatio = Math.max(1, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    const context = canvas.getContext('2d');
    if (!context) return;
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    context.clearRect(0, 0, width, height);
    if (!validLandmarks(landmarks)) return;
    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.lineWidth = Math.max(2, width / 190);
    context.strokeStyle = 'rgba(73, 217, 209, .95)';
    context.beginPath();
    HAND_CONNECTIONS.forEach(([from, to]) => {
      context.moveTo(landmarks[from][0] * width, landmarks[from][1] * height);
      context.lineTo(landmarks[to][0] * width, landmarks[to][1] * height);
    });
    context.stroke();
    landmarks.forEach(([x, y], index) => {
      context.beginPath();
      context.fillStyle = index === 0 ? '#ffb454' : '#f4f7ff';
      context.arc(x * width, y * height, Math.max(2.5, width / 125), 0, Math.PI * 2);
      context.fill();
    });
  }, [landmarks]);

  useEffect(() => {
    draw();
    if (typeof ResizeObserver === 'undefined' || !canvasRef.current) return;
    const observer = new ResizeObserver(draw);
    observer.observe(canvasRef.current);
    return () => observer.disconnect();
  }, [draw]);

  return <div className="collection-preview-pane collection-landmark-preview" aria-label="Detected hand landmarks">
    <span className="collection-preview-label">HAND LANDMARKS</span>
    <canvas ref={canvasRef} className="collection-landmark-canvas" />
    <div className="collection-angle-readout" aria-label="Live palm-axis angles">{(['xy', 'yz', 'xz'] as const).map(plane => <span key={plane}><b>{plane.toUpperCase()}</b>{angles ? `${angles[plane].toFixed(1)}°` : '—'}</span>)}</div>
    {!hasLandmarks && <div className="collection-landmark-empty"><span aria-hidden="true">◇</span><strong>No hand landmarks detected</strong><small>{expectHand ? 'Keep the complete hand and wrist inside the camera view.' : 'This is expected for the current no-hand prompt.'}</small></div>}
  </div>;
}

function WebcamPreview({ stream }: { stream: MediaStream | null }) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    video.srcObject = stream;
    if (stream) void video.play().catch(() => undefined);
    return () => { video.srcObject = null; };
  }, [stream]);
  return <video ref={videoRef} autoPlay muted playsInline aria-label="Live unmirrored PC webcam for data collection" />;
}

export default function DataCollection(props: Props) {
  const [dataset, setDataset] = useState<CollectionDataset>('original');
  return <CollectionWorkspace key={dataset} {...props} dataset={dataset} setDataset={setDataset} />;
}

function CollectionWorkspace({
  api, active, connected, cameraSessionId, ready, streamRevision, liveLandmarks, livePlaneAngles, cameraSource,
  webcamStream, captureWebcamFrame, setCameraSource, toggleCamera, dataset, setDataset,
}: Props & { dataset: CollectionDataset; setDataset: (dataset: CollectionDataset) => void }) {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [participant, setParticipant] = useState('');
  const [newParticipant, setNewParticipant] = useState('');
  const [stepIndex, setStepIndex] = useState(0);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [capturingBurst, setCapturingBurst] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [handedness, setHandedness] = useState<Handedness>('right');
  const [fingerOrientation, setFingerOrientation] = useState<FingerOrientation>('toward_camera');
  const [deleteArmed, setDeleteArmed] = useState(false);
  const [deleteSelectionArmed, setDeleteSelectionArmed] = useState(false);
  const [samples, setSamples] = useState<CollectedSample[]>([]);
  const [selectedSamples, setSelectedSamples] = useState<string[]>([]);
  const [lighting, setLighting] = useState('normal');
  const [distance, setDistance] = useState('medium');
  const [note, setNote] = useState('');
  const session = useRef('');
  const captureGeneration = useRef(0);
  const burstRequest = useRef<AbortController | null>(null);
  const collectingExtension = dataset === 'extension';
  const step = summary?.plan[stepIndex];
  const groups = [...new Set(summary?.plan.map(s => s.group) ?? [])];
  const count = step ? summary?.counts[step.id] ?? 0 : 0;
  const handCounts = handCountsFor(summary, step);
  const singleHand = step?.hand_mode === 'single';
  const requiresHands = !!step && step.hand_mode !== 'none';
  const complete = summary?.plan.filter(s => stepComplete(summary, s)).length ?? 0;
  const lastSave = summary?.recent[0];
  const guide = step ? (step.label === 'no_gesture'
    ? negativeGuides[step.view] ?? { symbol: negativeGroupSymbols[step.group] ?? '○', alt: step.instruction }
    : gestureGuides[step.label]) : undefined;
  const showGuide = !!guide && !busy && snapshot === null;
  const displayedLandmarks = snapshot ? snapshot.landmarks : connected && active ? liveLandmarks : undefined;
  const displayedAngles = snapshot && validPlaneAngles(snapshot.plane_angles) ? snapshot.plane_angles : connected && active ? livePlaneAngles : null;

  const collectionUrl = useCallback((path: string) =>
    `${api}/api/collection${path}${path.includes('?') ? '&' : '?'}dataset=${dataset}`, [api, dataset]);

  const request = useCallback(async (path: string, body?: object, signal?: AbortSignal) => {
    const response = await fetch(collectionUrl(path), {
      signal,
      ...(body === undefined ? {} : {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'The collection request failed.');
    return result;
  }, [collectionUrl]);

  const cancelCapture = useCallback(() => {
    captureGeneration.current++;
    burstRequest.current?.abort();
  }, []);

  useEffect(() => {
    if (!active) { cancelCapture(); return; }
    let cancelled = false;
    request(participant ? `?participant_id=${encodeURIComponent(participant)}` : '')
      .then(result => { if (!cancelled) { setSummary(result); setError(''); } })
      .catch(e => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; cancelCapture(); };
  }, [active, participant, request, cancelCapture]);

  useEffect(() => {
    if (!active || !participant || !step) return;
    let cancelled = false;
    request(`/samples?participant_id=${encodeURIComponent(participant)}&step_id=${encodeURIComponent(step.id)}`)
      .then((result: { samples: CollectedSample[] }) => {
        if (!cancelled) { setSamples(result.samples); setSelectedSamples([]); setDeleteSelectionArmed(false); }
      })
      .catch(e => { if (!cancelled) setError(e instanceof Error ? e.message : 'Could not load saved images.'); });
    return () => { cancelled = true; };
  }, [active, participant, step, request]);

  async function selectParticipant(id: string) {
    setBusy(true); setError(''); setSnapshot(null); setSamples([]); setSelectedSamples([]); setDeleteSelectionArmed(false);
    try {
      const result: Summary = await request('/participants', { participant_id: id });
      setParticipant(result.participant_id ?? id); setSummary(result); setNewParticipant('');
      session.current = `session-${new Date().toISOString().replace(/[^0-9]/g, '')}`;
      const next = result.plan.findIndex(s => !stepComplete(result, s));
      const nextIndex = Math.max(0, next);
      const choice = preferredCombination(result, result.plan[nextIndex]);
      setStepIndex(nextIndex); setHandedness(choice.hand); setFingerOrientation(choice.orientation); setDeleteArmed(false);
      setMessage(`Ready for ${result.participant_id}. Collect a few varied photos at each prompt.`);
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not open participant.'); }
    finally { setBusy(false); }
  }

  const capture = useCallback(async () => {
    setBusy(true); setError(''); setMessage('');
    const generation = ++captureGeneration.current;
    try {
      let result: Snapshot;
      if (cameraSource === 'webcam') {
        const image = await captureWebcamFrame();
        const form = new FormData();
        form.append('image', image, `webcam-${Date.now()}.jpg`);
        const response = await fetch(collectionUrl('/preview?source=webcam'), { method: 'POST', body: form });
        const payload = await response.json();
        if (!response.ok) throw new Error(typeof payload.detail === 'string' ? payload.detail : 'The webcam image could not be prepared for review.');
        result = payload as Snapshot;
      } else {
        result = await request('/preview', {});
      }
      if (generation === captureGeneration.current) setSnapshot(result);
    } catch (e) { setError(e instanceof Error ? e.message : 'Capture failed.'); }
    finally { setBusy(false); }
  }, [cameraSource, captureWebcamFrame, collectionUrl, request]);

  const captureBurst = useCallback(async () => {
    if (!collectingExtension || !cameraSessionId || !connected || !participant || !step || busy || snapshot || burstRequest.current) return;
    const pending = new AbortController();
    burstRequest.current = pending;
    setBusy(true);
    setCapturingBurst(true);
    setError('');
    setDeleteArmed(false);
    setDeleteSelectionArmed(false);
    setMessage(`Hold ${step.title} with the selected hand and angle while the burst captures.`);
    try {
      const result: { summary: Summary; saved: number; duplicates: number; error: string | null } = await request('/burst', {
        camera_session_id: cameraSessionId, participant_id: participant, session_id: session.current,
        step_id: step.id, handedness, finger_orientation: fingerOrientation, lighting, distance, note,
      }, pending.signal);
      if (pending.signal.aborted) return;
      setSummary(result.summary);
      setMessage(`Burst saved ${result.saved} of 30 photos for ${step.title}.` +
        (result.duplicates ? ` ${result.duplicates} already-saved photos skipped.` : ''));
      if (result.error) setError(result.error);
    } catch (e) {
      if (!pending.signal.aborted) {
        setError(e instanceof Error ? e.message : 'Burst capture failed.');
        setMessage('');
      }
    } finally {
      burstRequest.current = null;
      setCapturingBurst(false);
      setBusy(false);
    }
  }, [busy, cameraSessionId, collectingExtension, connected, distance, fingerOrientation, handedness,
    lighting, note, participant, request, snapshot, step]);

  async function uploadPhoto(file?: File) {
    if (!file || !participant || !step || busy || snapshot) return;
    setBusy(true); setError(''); setMessage('');
    const generation = ++captureGeneration.current;
    let bitmap: ImageBitmap | null = null;
    try {
      if (!['image/jpeg', 'image/png', 'image/webp', 'image/bmp'].includes(file.type.toLowerCase()) && !(file.type === '' && /\.(jpe?g|png|webp|bmp)$/i.test(file.name))) {
        throw new Error('Choose a JPEG, PNG, WebP, or BMP photo.');
      }
      if (!file.size || file.size > 20_000_000) throw new Error('Choose a nonempty photo no larger than 20 MB.');
      bitmap = await createImageBitmap(file);
      if (!bitmap.width || !bitmap.height) throw new Error('The photo has invalid dimensions.');
      const scale = Math.min(1, 2560 / Math.max(bitmap.width, bitmap.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      const context = canvas.getContext('2d');
      if (!context) throw new Error('This browser could not prepare the photo.');
      context.fillStyle = '#ffffff'; context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      const jpeg = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value => value ? resolve(value) : reject(new Error('The photo could not be converted to JPEG.')), 'image/jpeg', .93));
      if (jpeg.size > 8_000_000) throw new Error('The converted photo exceeds 8 MB. Resize it and upload it again.');
      if (generation !== captureGeneration.current) return;
      const form = new FormData();
      form.append('image', jpeg, `${file.name.replace(/\.[^.]+$/, '') || 'uploaded-photo'}.jpg`);
      const response = await fetch(collectionUrl(`/image-preview?source=${cameraSource}`), { method: 'POST', body: form });
      const payload = await response.json();
      if (!response.ok) throw new Error(typeof payload.detail === 'string' ? payload.detail : 'The uploaded photo could not be prepared for review.');
      if (generation === captureGeneration.current) {
        setSnapshot(payload as Snapshot);
        setMessage(`Photo prepared for review as ${cameraSource === 'webcam' ? 'PC webcam' : 'NCM board camera'} data. Confirm the human label before saving.`);
      }
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'The photo could not be opened.'); }
    finally { bitmap?.close(); setBusy(false); }
  }

  const save = useCallback(async () => {
    if (!snapshot || !step) return;
    setBusy(true); setError('');
    try {
      const result: { summary: Summary; image_path: string } = await request('/samples', { token: snapshot.token, participant_id: participant,
        session_id: session.current, step_id: step.id, handedness: singleHand ? handedness : step.hand_mode === 'both' ? 'both' : 'none',
        finger_orientation: singleHand ? fingerOrientation : 'none',
        lighting, distance, note });
      setSummary(result.summary); setSnapshot(null);
      let savedMessage = `Saved ${step.title} / ${viewLabel(step.view)} / ${singleHand ? `${handedness} hand / ${fingerOrientation === 'toward_camera' ? 'fingers toward camera' : 'fingers away from camera'}` : step.hand_mode === 'both' ? 'both hands' : 'no hand'}. ${result.image_path}`;
      if (!collectingExtension && step.per_orientation_target && !stepComplete(result.summary, step)) {
        const nextChoice = preferredCombination(result.summary, step);
        if (nextChoice.hand !== handedness || nextChoice.orientation !== fingerOrientation) {
          setHandedness(nextChoice.hand); setFingerOrientation(nextChoice.orientation);
          savedMessage += ` Next: ${nextChoice.hand} hand, ${nextChoice.orientation === 'toward_camera' ? 'fingers toward camera' : 'fingers away from camera'}.`;
        }
      }
      setMessage(savedMessage); setDeleteArmed(false);
      if (!collectingExtension && stepComplete(result.summary, step)) {
        const next = result.summary.plan.findIndex((s: Step, index: number) => index > stepIndex && !stepComplete(result.summary, s));
        if (next >= 0) {
          const nextChoice = preferredCombination(result.summary, result.summary.plan[next]);
          setStepIndex(next); setHandedness(nextChoice.hand); setFingerOrientation(nextChoice.orientation);
        }
      }
    } catch (e) { setError(e instanceof Error ? e.message : 'Save failed.'); }
    finally { setBusy(false); }
  }, [collectingExtension, distance, fingerOrientation, handedness, lighting, note, participant, request, singleHand, snapshot, step, stepIndex]);

  useEffect(() => {
    const handleShortcut = (event: KeyboardEvent) => {
      if (!active || busy || event.repeat || event.isComposing || isFormControl(event.target)) return;
      if (deleteArmed || deleteSelectionArmed) return;
      if (event.code === 'KeyB' && !event.ctrlKey && !event.metaKey && !event.altKey
          && collectingExtension && cameraSessionId && connected && participant && step && !snapshot) {
        event.preventDefault();
        void captureBurst();
        return;
      }
      if (event.code !== 'Space' && event.key !== ' ') return;
      if (snapshot && step) {
        event.preventDefault();
        void save();
      } else if (participant && connected && step) {
        event.preventDefault();
        void capture();
      }
    };
    window.addEventListener('keydown', handleShortcut);
    return () => window.removeEventListener('keydown', handleShortcut);
  }, [active, busy, cameraSessionId, capture, captureBurst, collectingExtension, connected,
    deleteArmed, deleteSelectionArmed, participant, save, snapshot, step]);

  async function deleteLast() {
    if (!participant || !lastSave) return;
    setBusy(true); setError('');
    try {
      const result: { summary: Summary; deleted: RecentSample } = await request('/samples/delete-last', { participant_id: participant });
      setSummary(result.summary); setDeleteArmed(false);
      if (step) {
        const choice = preferredCombination(result.summary, step);
        setHandedness(choice.hand); setFingerOrientation(choice.orientation);
      }
      setMessage(`Deleted last image: ${pretty(result.deleted.label)} / ${viewLabel(result.deleted.view)} / ${handLabel(result.deleted.handedness)}.`);
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not delete the last image.'); }
    finally { setBusy(false); }
  }

  async function deleteSelected() {
    if (!participant || !selectedSamples.length) return;
    setBusy(true); setError(''); setMessage('');
    try {
      const result: { summary: Summary; deleted: CollectedSample[] } = await request('/samples/delete-selected', {
        participant_id: participant, sample_refs: selectedSamples,
      });
      setSummary(result.summary); setSelectedSamples([]); setDeleteSelectionArmed(false); setDeleteArmed(false);
      if (step) {
        const choice = preferredCombination(result.summary, step);
        setHandedness(choice.hand); setFingerOrientation(choice.orientation);
      }
      setMessage(`Deleted ${result.deleted.length} selected image${result.deleted.length === 1 ? '' : 's'} and matching label file${result.deleted.length === 1 ? '' : 's'}.`);
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not delete the selected images.'); }
    finally { setBusy(false); }
  }

  function toggleSample(reference: string) {
    setDeleteSelectionArmed(false);
    setSelectedSamples(current => current.includes(reference) ? current.filter(item => item !== reference) : [...current, reference]);
  }

  function changeStep(index: number) {
    setStepIndex(index); setSnapshot(null); setMessage(''); setError(''); setDeleteArmed(false);
    setSamples([]); setSelectedSamples([]); setDeleteSelectionArmed(false);
    if (summary) {
      const choice = preferredCombination(summary, summary.plan[index]);
      setHandedness(choice.hand); setFingerOrientation(choice.orientation);
    }
  }

  function jumpToGroup(group: string) {
    if (!summary) return;
    const next = summary.plan.findIndex(s => s.group === group && !stepComplete(summary, s));
    const first = summary.plan.findIndex(s => s.group === group);
    if (first >= 0) changeStep(next >= 0 ? next : first);
  }

  function jumpToNegatives() {
    if (!summary) return;
    const next = summary.plan.findIndex(s => s.label === 'no_gesture' && !stepComplete(summary, s));
    const first = summary.plan.findIndex(s => s.label === 'no_gesture');
    if (first >= 0) changeStep(next >= 0 ? next : first);
  }

  return <div hidden={!active} className="collection-page">
    <div className="section-heading"><div><p className="eyebrow">05 · TRAINING IMAGES</p><h2>Data Collection</h2><p className="collection-intro">{collectingExtension ? 'Collect reviewed photos for the six new gestures.' : 'Collect original commands, resting poses, and difficult no-gesture scenes.'}</p></div>
      <div className="heading-actions">
        <label className="secondary-button file-button" aria-disabled={busy || !participant || !step || !!snapshot}>Upload photo<input type="file" accept="image/jpeg,image/png,image/webp,image/bmp" aria-label="Upload a photo for the current collection prompt" disabled={busy || !participant || !step || !!snapshot} onChange={event => { void uploadPhoto(event.target.files?.[0]); event.target.value = ''; }} /></label>
        <label className="camera-source-control">Camera source<select aria-label="Data collection camera source" value={cameraSource} disabled={connected || busy} onChange={event => setCameraSource(event.target.value as CameraSource)}><option value="ncm">NCM board camera</option><option value="webcam">PC webcam</option></select></label>
        <button type="button" className="primary-button" disabled={!ready || busy} onClick={toggleCamera}>{connected ? `Disconnect ${cameraSource === 'webcam' ? 'webcam' : 'board camera'}` : `Connect ${cameraSource === 'webcam' ? 'webcam' : 'board camera'}`}</button>
      </div></div>
    <div className="collection-storage"><label className="camera-source-control">Collection dataset<select value={dataset} disabled={busy || !!snapshot} onChange={e => setDataset(e.target.value as CollectionDataset)}><option value="original">Original commands and negatives</option><option value="extension">Six new gestures</option></select></label><strong>{summary?.root ?? 'Loading storage…'}</strong><small>{summary?.participants.length ?? 0} participants · {summary?.total ?? 0} images for this person</small></div>
    <div className="collection-layout">
      <aside className="panel collection-controls">
        <div className="panel-header"><div>PARTICIPANT & CONDITIONS</div></div>
        <div className="collection-fields">
          {collectingExtension && <div className="collection-condition-grid">
            <label>Gesture<select value={step?.group ?? ''} disabled={!participant || !summary || busy || !!snapshot} onChange={e => jumpToGroup(e.target.value)}>{groups.map(group => <option value={group} key={group}>{group}</option>)}</select></label>
            <label>Hand surface<select value={stepIndex} disabled={!participant || !step || busy || !!snapshot} onChange={e => changeStep(Number(e.target.value))}>{summary?.plan.map((s, i) => s.label === step?.label ? <option value={i} key={s.id}>{viewLabel(s.view)}</option> : null)}</select></label>
          </div>}
          <label>Continue a participant<select aria-label="Continue a participant" value={participant} disabled={busy || !!snapshot} onChange={e => { if (e.target.value) void selectParticipant(e.target.value); }}><option value="">Select a person</option>{summary?.participants.map(id => <option key={id} value={id}>{id}</option>)}</select></label>
          <form onSubmit={e => { e.preventDefault(); void selectParticipant(newParticipant); }}><label>New participant ID<input aria-label="New participant ID" placeholder="person-001" maxLength={48} value={newParticipant} disabled={busy || !!snapshot} onChange={e => setNewParticipant(e.target.value)} /></label><button className="secondary-button wide" disabled={!newParticipant.trim() || busy || !!snapshot}>Create / open participant</button></form>
          <p className="collection-help">Use the same ID for the same person on every visit. Use IDs instead of names, and collect with their permission. Photos may include faces and stay on this PC.</p>
          <div className="collection-condition-grid"><label>Hand shown<select value={singleHand ? handedness : step?.hand_mode === 'both' ? 'both' : 'none'} disabled={!singleHand || busy || !!snapshot} onChange={e => setHandedness(e.target.value as Handedness)}>{singleHand ? <><option value="right">Right hand</option><option value="left">Left hand</option></> : <option value={step?.hand_mode === 'both' ? 'both' : 'none'}>{step?.hand_mode === 'both' ? 'Both hands' : 'No hand required'}</option>}</select></label><label>Finger angle<select value={singleHand ? fingerOrientation : 'none'} disabled={!singleHand || busy || !!snapshot} onChange={e => setFingerOrientation(e.target.value as FingerOrientation)}>{singleHand ? allowedOrientations(step).map(orientation => <option key={orientation} value={orientation}>{orientation === 'toward_camera' ? 'Toward camera' : 'Away from camera'}</option>) : <option value="none">Not applicable</option>}</select></label></div>
          <div className="collection-condition-grid"><label>Lighting<select value={lighting} disabled={busy || !!snapshot} onChange={e => setLighting(e.target.value)}><option value="normal">Normal</option><option value="dim">Dim</option><option value="backlit">Window behind</option></select></label><label>Distance<select value={distance} disabled={busy || !!snapshot} onChange={e => setDistance(e.target.value)}><option value="near">Near</option><option value="medium">Medium</option><option value="far">Far</option></select></label></div>
          <label>Notes (optional)<textarea value={note} disabled={busy || !!snapshot} maxLength={500} onChange={e => setNote(e.target.value)} placeholder="e.g. index finger missed at this angle" /></label>
        </div>
      </aside>
      <div className="collection-main">
        {step && <article className="collection-prompt">
          <div className="collection-symbol" aria-hidden="true">{arrows[step.label]}</div>
          <div className="collection-prompt-copy"><p className="eyebrow">{step.group.toUpperCase()} · {stepIndex + 1} / {summary?.plan.length}</p><h3>{step.title} <span>/ {viewLabel(step.view)}</span></h3><p>{step.instruction}</p><small>{step.variation}</small>
            {step.group === 'Commands' && <button type="button" className="secondary-button" disabled={busy || !!snapshot} onClick={jumpToNegatives}>Go to no-gesture collection</button>}
            {step.training_use !== 'hand_classifier' && <small>{step.training_use === 'context_only' ? 'Posture/context example: saved for future context-aware training and testing; excluded from single-hand classifier training.' : 'Detector/tracking example: saved as a reviewed raw image; excluded from single-hand classifier training.'}</small>}
            {step.per_orientation_target ? <div className="collection-hand-options" role="group" aria-label="Choose the hand and finger angle to collect">
              {(['right', 'left'] as Handedness[]).map(hand => <section key={hand} className={handedness === hand ? 'active' : ''}><header><span>{hand === 'right' ? 'R' : 'L'}</span><strong>{hand === 'right' ? 'Right hand' : 'Left hand'}</strong><small>{handCounts[hand]} / {step.per_hand_target}</small></header><div>
                {allowedOrientations(step).map(orientation => {
                  const orientationCounts = orientationCountsFor(summary, step, hand);
                  const activeChoice = handedness === hand && fingerOrientation === orientation;
                  return <button key={orientation} type="button" className={activeChoice ? 'active' : ''} aria-pressed={activeChoice} disabled={busy || !!snapshot} onClick={() => { setHandedness(hand); setFingerOrientation(orientation); }}><span aria-hidden="true">{orientation === 'toward_camera' ? '⇣' : '⇡'}</span><strong>{orientationLabel(orientation)}</strong><small>{orientationCounts[orientation]} / {step.per_orientation_target}</small></button>;
                })}
              </div></section>)}
            </div> : <div className="collection-hand-free"><span aria-hidden="true">✓</span> {step.hand_mode === 'both' ? 'Show both hands for this prompt' : 'No hand required for this prompt'}</div>}
          </div>
          {showGuide && <figure key={step.id} className={`collection-gesture-guide ${step.label === 'no_gesture' ? 'is-negative' : ''}`} data-gesture-guide={step.id}>
            <figcaption><span>{step.label === 'no_gesture' && !negativeGuides[step.view] ? 'SCENE CATEGORY' : 'VISUAL EXAMPLE'}</span><strong>{step.label === 'no_gesture' ? 'Not a command' : singleHand ? `${handedness} hand · ${fingerOrientation === 'toward_camera' ? 'toward camera' : 'away from camera'}` : 'Copy this pose'}</strong></figcaption>
            <div className={`collection-guide-pose collection-guide-view-${step.view}`}>
              {guide.src ? <img className={`collection-guide-image collection-guide-direction-${step.label} ${singleHand ? `collection-guide-hand-${handedness} collection-guide-angle-${fingerOrientation}` : ''}`} src={guide.src} alt={`${guide.alt}${singleHand ? ` using the ${handedness} hand with ${orientationLabel(fingerOrientation).toLowerCase()}` : ''}`} /> : <span className={`collection-guide-symbol ${singleHand ? `collection-guide-hand-${handedness}` : ''}`} role="img" aria-label={`${guide.alt}${singleHand ? ` using the ${handedness} hand` : ''}`}>{guide.symbol}</span>}
              {['left', 'right', 'up', 'down'].includes(step.label) && <span className="collection-guide-direction-arrow" aria-hidden="true">{arrows[step.label]}</span>}
              {step.label === 'no_gesture' && <span className="collection-guide-no-command" aria-hidden="true">×</span>}
              <span className="collection-guide-view-symbol" aria-hidden="true">{viewSymbols[step.view] ?? '◎'}</span>
              {singleHand && <span className="collection-guide-depth" aria-hidden="true">{fingerOrientation === 'toward_camera' ? <><b>FINGERS</b><i>→</i><b>CAMERA</b></> : <><b>CAMERA</b><i>→</i><b>FINGERS</b></>}</span>}
            </div>
          </figure>}
          <div className="collection-count"><strong>{count}<span> / {step.target}</span></strong><small>images saved</small></div>
        </article>}
        <article className="panel">
          <div className="panel-header"><div>{snapshot ? 'REVIEW THIS IMAGE' : cameraSource === 'webcam' ? 'PC WEBCAM' : 'BOARD CAMERA'}</div><span>{snapshot ? `${snapshot.source === 'webcam' ? 'WEBCAM' : 'NCM'} FRAME ${snapshot.frame_id} · RAW IMAGE KEPT CLEAN` : 'RAW IMAGE + LIVE HAND LANDMARKS'}</span></div>
          <div className="collection-preview">
            <div className="collection-preview-pane collection-image-preview">
              <span className="collection-preview-label">{snapshot ? 'CAPTURED IMAGE' : connected && active ? 'LIVE CAMERA' : 'CAMERA'}</span>
              {snapshot ? <img src={snapshot.image_url} alt={`Captured ${step?.title} image for review`} /> : connected && active ? cameraSource === 'webcam' ? <WebcamPreview stream={webcamStream} /> : <img src={`${api}/api/ncm/stream.mjpg?collection=${streamRevision}`} alt="Live NCM board camera for data collection" /> : <div className="collection-empty"><span aria-hidden="true">◎</span><strong>Connect a camera or upload a photo</strong><p>Select a participant, follow the prompt, and capture or upload an image. Uploaded photos enter the same label review before saving.</p></div>}
            </div>
            <HandLandmarkPreview landmarks={displayedLandmarks} angles={displayedAngles} expectHand={requiresHands} />
          </div>
          <div className="collection-review">
            {snapshot ? <><p>Does this image match <strong>{step?.title} / {viewLabel(step?.view ?? '')}</strong>? Press <kbd>Space</kbd> to confirm the label and save it, even if the current model is wrong.</p><small>Model: {pretty(snapshot.prediction)} · {snapshot.has_features ? 'matching landmarks shown beside the image' : 'raw image saved for later extraction'}{snapshot.reason ? ` · ${snapshot.reason}` : ''}</small><div className="heading-actions"><button className="secondary-button" disabled={busy} onClick={() => setSnapshot(null)}>Retake</button><button className="primary-button" aria-keyshortcuts="Space" disabled={busy} onClick={() => void save()}>{busy ? 'Saving…' : 'Confirm label & save image · Space'}</button></div></> : <>
              <p>Move slightly between photos. {step?.label === 'no_gesture' ? 'Follow the ordinary non-command activity in the prompt and review the frozen frame before saving.' : 'Keep the intended gesture recognizable and the whole hand in view.'}</p>
              <div className="heading-actions">
                <button className="primary-button" aria-keyshortcuts="Space" disabled={busy || !participant || !connected || !step} onClick={() => void capture()}>{busy && !capturingBurst ? 'Capturing…' : 'Capture image · Space'}</button>
                {collectingExtension && <button type="button" className="secondary-button" aria-keyshortcuts="B" disabled={busy || !participant || !connected || !cameraSessionId || !step} onClick={() => void captureBurst()}>{capturingBurst ? 'Capturing burst…' : 'Burst capture (30) · B'}</button>}
              </div>
            </>}
          </div>
        </article>
        {error && <p className="collection-error" role="alert">{error}</p>}
        {message && <p className="collection-message" role="status">{message}</p>}
        <article className="panel collection-gallery">
          <div className="panel-header"><div>SAVED IMAGES FOR THIS SECTION</div><span>{samples.length} / {step?.target ?? 12} IMAGES</span></div>
          <div className="collection-gallery-body">
            <div className="collection-gallery-actions"><p>Select one or more images to remove. Deleting also removes their matching training labels.</p><div className="heading-actions"><button type="button" className="secondary-button" disabled={!samples.length || busy || !!snapshot} onClick={() => setSelectedSamples(selectedSamples.length === samples.length ? [] : samples.map(sample => sample.sample_ref))}>{selectedSamples.length === samples.length && samples.length ? 'Clear selection' : 'Select all'}</button><button type="button" className="danger-button" disabled={!selectedSamples.length || busy || !!snapshot} onClick={() => setDeleteSelectionArmed(true)}>Delete selected ({selectedSamples.length})</button></div></div>
            {deleteSelectionArmed && !!selectedSamples.length && <div className="collection-delete-confirm" role="alert"><p>Permanently delete {selectedSamples.length} selected image{selectedSamples.length === 1 ? '' : 's'} and matching label file{selectedSamples.length === 1 ? '' : 's'}?</p><div className="heading-actions"><button type="button" className="secondary-button" disabled={busy} onClick={() => setDeleteSelectionArmed(false)}>Cancel</button><button type="button" className="danger-button confirm" disabled={busy} onClick={() => void deleteSelected()}>{busy ? 'Deleting…' : `Yes, delete ${selectedSamples.length}`}</button></div></div>}
            {participant && step ? samples.length ? <div className="collection-image-grid">{samples.map((sample, index) => {
              const selected = selectedSamples.includes(sample.sample_ref);
              return <label key={sample.sample_ref} className={selected ? 'selected' : ''}><input type="checkbox" aria-label={`Select saved image ${index + 1}`} checked={selected} disabled={busy || !!snapshot} onChange={() => toggleSample(sample.sample_ref)} /><img src={collectionUrl(`/image?participant_id=${encodeURIComponent(participant)}&sample_ref=${encodeURIComponent(sample.sample_ref)}`)} alt={`Saved ${pretty(sample.label)} training image ${index + 1}`} /><span><strong>{handLabel(sample.handedness)}</strong><small>{orientationLabel(sample.finger_orientation)}</small></span></label>;
            })}</div> : <p className="empty-note">No images saved for this section yet.</p> : <p className="empty-note">Select or create a participant to view saved images.</p>}
          </div>
        </article>
        <article className="panel collection-progress"><div className="panel-header"><div>COLLECTION PROGRESS</div><span>{complete} / {summary?.plan.length ?? 0} PROMPTS COMPLETE</span></div><div className="collection-fields">
          {!collectingExtension && <>
            <div className="heading-actions"><button type="button" className="secondary-button" disabled={!summary || busy || !!snapshot} onClick={jumpToNegatives}>Start / resume no-gesture prompts</button></div>
            <label>Jump to a section<select aria-label="Collection section" value={step?.group ?? ''} disabled={!summary || busy || !!snapshot} onChange={e => jumpToGroup(e.target.value)}>{groups.map(group => <option value={group} key={group}>{group}</option>)}</select></label>
          </>}
          <label>Jump to a prompt<select aria-label="Collection prompt" value={stepIndex} disabled={busy || !!snapshot} onChange={e => changeStep(Number(e.target.value))}>{groups.map(group => <optgroup label={group} key={group}>{summary?.plan.map((s, i) => s.group === group ? <option value={i} key={s.id}>{stepComplete(summary, s) ? '✓ ' : ''}{i + 1}. {viewLabel(s.view)} ({summary.counts[s.id] ?? 0}/{s.target})</option> : null)}</optgroup>)}</select></label>
          <progress value={complete} max={summary?.plan.length || 1} aria-label="Completed collection prompts" />
          <div className="heading-actions"><button className="secondary-button" disabled={stepIndex === 0 || busy || !!snapshot} onClick={() => changeStep(stepIndex - 1)}>Previous prompt</button><button className="secondary-button" disabled={!summary || stepIndex >= summary.plan.length - 1 || busy || !!snapshot} onClick={() => changeStep(stepIndex + 1)}>Skip / next prompt</button></div>
          {!collectingExtension && <p className="collection-help">Collect the sections you can complete now. Resting poses, everyday activity, and two-hand scenes are available in the section menu.</p>}
          <div className="collection-recent">
            <div className="collection-recent-heading"><strong>Recent saves</strong><button type="button" className="danger-button" disabled={!lastSave || busy || !!snapshot} onClick={() => setDeleteArmed(true)}>Delete last image</button></div>
            {deleteArmed && lastSave && <div className="collection-delete-confirm" role="alert"><p>Permanently delete the latest image and its label?<small>{pretty(lastSave.label)} · {viewLabel(lastSave.view)} · {handLabel(lastSave.handedness)}</small></p><div className="heading-actions"><button type="button" className="secondary-button" disabled={busy} onClick={() => setDeleteArmed(false)}>Cancel</button><button type="button" className="danger-button confirm" disabled={busy} onClick={() => void deleteLast()}>{busy ? 'Deleting…' : 'Yes, delete last image'}</button></div></div>}
            {summary?.recent.length ? summary.recent.map((r, index) => <div className="collection-recent-entry" key={r.sample_id + r.image_path}><span>{index === 0 ? 'LATEST' : String(index + 1).padStart(2, '0')}</span><div>{pretty(r.label)} · {viewLabel(r.view)} · {handLabel(r.handedness)}<small>{r.image_path}</small></div></div>) : <small>No images saved for this participant yet.</small>}
          </div>
        </div></article>
      </div>
    </div>
  </div>;
}
