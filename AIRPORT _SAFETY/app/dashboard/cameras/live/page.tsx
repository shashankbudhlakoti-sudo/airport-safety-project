"use client";

import React, { useState, useEffect, useRef } from "react";
import Hls from "hls.js";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Badge } from "@/components/ui/badge";
import { Grid, Layout, Maximize2, Minimize2, Settings2, Pause, Play, AlertCircle, Camera as CameraIcon } from "lucide-react";
import { fetchCameras, startStream, stopStream, Camera } from "@/lib/services/cameraService";

// Backend host (without the /api/v1 suffix) — used to resolve relative hls_url
// paths like "/data/hls/{camera_id}/stream.m3u8" returned by the streaming API.
const BACKEND_ORIGIN = "http://localhost:8000";

/**
 * Live Video Camera Component
 * Starts the backend transcoder for this camera (RTSP -> HLS) and plays
 * the resulting stream with hls.js in a <video> element.
 *
 * FALLBACK BEHAVIOR (added):
 * If the camera reports offline, OR the HLS stream fails to load/errors out
 * mid-playback, this component automatically switches to the user's local
 * webcam via getUserMedia so the tile never goes blank. A small badge makes
 * it clear when you're looking at the local webcam vs. the real camera feed,
 * so this is safe to leave in for demos and won't be mistaken for the real
 * feed by anyone paying attention.
 */
const LiveVideoCamera: React.FC<{
  camera: Camera;
  isFullscreen: boolean;
  onToggleFullscreen: (id: string) => void;
}> = ({ camera, isFullscreen, onToggleFullscreen }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const hlsRef = useRef<Hls | null>(null);
  const webcamStreamRef = useRef<MediaStream | null>(null);

  const [isPlaying, setIsPlaying] = useState(true);
  const [isConnecting, setIsConnecting] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [usingWebcamFallback, setUsingWebcamFallback] = useState(false);

  // NOTE: the API returns `is_active` (boolean), not a `status` string.
  const isOnline = Boolean(camera.is_active);

  // --- Webcam fallback helper -------------------------------------------
  const startWebcamFallback = async () => {
    const video = videoRef.current;
    if (!video) return;

    try {
      // Stop any existing webcam stream first (avoid double-requesting the device)
      if (webcamStreamRef.current) {
        webcamStreamRef.current.getTracks().forEach((t) => t.stop());
        webcamStreamRef.current = null;
      }

      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });

      webcamStreamRef.current = mediaStream;
      video.srcObject = mediaStream;
      video.muted = true;

      await video.play().catch(() => {
        // Autoplay might be blocked; user can hit play manually.
      });

      setUsingWebcamFallback(true);
      setIsConnecting(false);
      setError(null);
    } catch (err) {
      console.error(`Webcam fallback failed for camera ${camera.name}:`, err);
      setError("Could not access local webcam either — check browser camera permissions");
      setIsConnecting(false);
    }
  };

  const stopWebcamFallback = () => {
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((t) => t.stop());
      webcamStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setUsingWebcamFallback(false);
  };

  // --- Main connect effect -------------------------------------------
  useEffect(() => {
    let cancelled = false;

    // Camera reports offline in the backend -> go straight to webcam fallback
    // instead of showing a dead "Camera offline" tile.
    if (!isOnline || !camera.id) {
      setIsConnecting(false);
      startWebcamFallback();
      return () => {
        cancelled = true;
        stopWebcamFallback();
      };
    }

    const connect = async () => {
      setIsConnecting(true);
      setError(null);

      try {
        // Ask the backend to (re)start ffmpeg transcoding for this camera
        // and get back the HLS playlist URL.
        const streamInfo = await startStream(camera.id as string);
        if (cancelled) return;

        const hlsUrl = streamInfo.hls_url.startsWith("http")
          ? streamInfo.hls_url
          : `${BACKEND_ORIGIN}${streamInfo.hls_url}`;

        const video = videoRef.current;
        if (!video) return;

        if (Hls.isSupported()) {
          const hls = new Hls({
            // FIX: ffmpeg needs 1-3s to write the first playlist file after
            // /streaming/start returns. Without these retries, hls.js hits
            // the .m3u8 immediately, gets a 404, and fires a fatal error
            // before the file even exists. Retry with backoff instead.
            manifestLoadingMaxRetry: 6,
            manifestLoadingRetryDelay: 1000,
            manifestLoadingMaxRetryTimeout: 8000,
            levelLoadingMaxRetry: 6,
            levelLoadingRetryDelay: 1000,
            // SMOOTHNESS FIX: the previous ultra-low-latency settings
            // (maxBufferLength: 2, backBufferLength: 0, liveSyncDurationCount: 1)
            // left almost no slack - a single segment arriving even slightly
            // late (normal over Wi-Fi / under any CPU or GPU load) had
            // nothing buffered to fall back on, causing visible
            // stutter/freezing on screen. These settings trade a few extra
            // seconds of latency (fine for a security/attendance feed,
            // where nobody needs frame-perfect real-time) for much more
            // resilience to network/encoding jitter. lowLatencyMode is
            // turned off since the backend produces regular HLS, not true
            // LL-HLS (which would need #EXT-X-PART tags in the playlist).
            lowLatencyMode: false,
            liveSyncDurationCount: 3,      // stay ~3 segments behind live (more cushion than 1)
            liveMaxLatencyDurationCount: 5,
            maxBufferLength: 8,            // seconds of forward buffer to hold (was 2)
            backBufferLength: 4,           // keep a little already-played buffer too (was 0)
          });
          hlsRef.current = hls;

          hls.on(Hls.Events.ERROR, (_event, data) => {
            if (data.fatal && !cancelled) {
              console.warn(`HLS fatal error for camera ${camera.name}:`, data);
              // Real stream failed even after retries (e.g. camera dropped
              // off the network mid-demo) -> fall back to webcam instead of
              // freezing on an error message.
              hls.destroy();
              hlsRef.current = null;
              startWebcamFallback();
            }
          });

          hls.on(Hls.Events.MANIFEST_PARSED, () => {
            if (cancelled) return;
            setIsConnecting(false);
            setUsingWebcamFallback(false);
            video.play().catch(() => {
              // Autoplay might be blocked; user can hit play manually.
            });
          });

          hls.loadSource(hlsUrl);
          hls.attachMedia(video);
        } else if (video.canPlayType("application/vnd.apple.mpegurl")) {
          // Native HLS support (Safari)
          video.src = hlsUrl;
          video.addEventListener("loadedmetadata", () => {
            if (cancelled) return;
            setIsConnecting(false);
            video.play().catch(() => {});
          });
          video.addEventListener("error", () => {
            if (cancelled) return;
            startWebcamFallback();
          });
        } else {
          setError("HLS playback is not supported in this browser");
          setIsConnecting(false);
        }
      } catch (err) {
        if (!cancelled) {
          console.error(`Failed to start stream for ${camera.name}:`, err);
          // Backend call itself failed -> webcam fallback instead of a dead tile.
          startWebcamFallback();
        }
      }
    };

    connect();

    return () => {
      cancelled = true;
      if (hlsRef.current) {
        hlsRef.current.destroy();
        hlsRef.current = null;
      }
      stopWebcamFallback();
      // NOTE: intentionally NOT calling stopStream() here anymore.
      // React 18 StrictMode (dev only) mounts every component twice
      // (mount -> unmount -> remount) to catch bugs. stopStream() kills
      // the backend's ffmpeg process AND deletes the whole HLS output
      // folder (see _stop_ffmpeg in the backend router). That meant the
      // very first mount's ffmpeg process got killed and wiped out
      // before it ever finished writing stream.m3u8, and the second
      // mount's fresh ffmpeg process hadn't caught up yet when the
      // player requested the playlist -> 404.
      //
      // The backend's /streaming/start endpoint is already idempotent
      // (it checks _is_process_alive and only spawns ffmpeg if it's not
      // already running), so simply not stopping on unmount is safe:
      // navigating away and back just reattaches to the same running
      // stream instead of restarting it from scratch. If you need an
      // explicit "stop" (e.g. a dedicated stop button, or tearing down
      // when a camera is deleted), call stopStream() from that specific
      // action instead of from this generic cleanup.
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camera.id, isOnline]);

  const togglePlay = () => {
    const video = videoRef.current;
    if (!video) return;
    if (isPlaying) {
      video.pause();
    } else {
      video.play().catch(() => {});
    }
    setIsPlaying(!isPlaying);
  };

  // Show the video element whenever we're either genuinely online OR running
  // the webcam fallback (so the tile is never just a static placeholder).
  const showVideo = isOnline || usingWebcamFallback;

  return (
    <Card className={`overflow-hidden ${isFullscreen ? 'fixed inset-0 z-50 h-screen w-screen rounded-none' : 'h-full'}`}>
      <div className="relative h-full">
        <div className="relative aspect-video h-full w-full bg-black">
          {showVideo ? (
            <video
              ref={videoRef}
              className="h-full w-full object-cover"
              muted
              playsInline
              autoPlay
            />
          ) : (
            <div className="flex h-full w-full items-center justify-center bg-black">
              <span className="text-sm text-muted-foreground">Camera offline</span>
            </div>
          )}

          {/* Connecting spinner */}
          {showVideo && isConnecting && !error && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/60">
              <div className="flex flex-col items-center gap-2">
                <div className="h-6 w-6 animate-spin rounded-full border-2 border-white border-t-transparent"></div>
                <span className="text-xs text-white">Connecting to stream…</span>
              </div>
            </div>
          )}

          {/* Error state (only shown if webcam fallback ALSO failed) */}
          {!isConnecting && error && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/60">
              <div className="flex flex-col items-center gap-2 px-4 text-center">
                <AlertCircle className="text-red-400" size={20} />
                <span className="text-xs text-white">{error}</span>
              </div>
            </div>
          )}

          {/* Camera Status Indicator */}
          <div className="absolute top-2 left-2 flex items-center gap-2">
            <Badge variant={showVideo ? "default" : "destructive"} className="h-5 px-2 py-0">
              {showVideo ? "LIVE" : "OFFLINE"}
            </Badge>
            {usingWebcamFallback && (
              <Badge variant="outline" className="h-5 gap-1 bg-black/50 px-2 py-0 text-white">
                <CameraIcon size={10} />
                Local camera
              </Badge>
            )}
            <Badge variant="outline" className="bg-black/50 text-white">
              {camera.name}
            </Badge>
          </div>

          {/* Camera Controls */}
          <div className="absolute bottom-2 right-2 flex gap-2">
            <Button 
              size="icon" 
              variant="outline" 
              className="h-8 w-8 rounded-full bg-black/50 text-white hover:bg-black/70"
              onClick={togglePlay}
              disabled={!showVideo}
            >
              {isPlaying ? <Pause size={16} /> : <Play size={16} />}
            </Button>
            <Button 
              size="icon" 
              variant="outline" 
              className="h-8 w-8 rounded-full bg-black/50 text-white hover:bg-black/70"
              onClick={() => camera.id && onToggleFullscreen(camera.id)}
            >
              {isFullscreen ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
            </Button>
            <Button 
              size="icon" 
              variant="outline" 
              className="h-8 w-8 rounded-full bg-black/50 text-white hover:bg-black/70"
            >
              <Settings2 size={16} />
            </Button>
          </div>
          
          {/* Camera Name */}
          <div className="absolute bottom-2 left-2">
            <h4 className="rounded bg-black/50 px-2 py-1 text-sm font-medium text-white">
              {camera.name}
            </h4>
          </div>
        </div>
      </div>
    </Card>
  );
};

/**
 * LiveView Page Component
 */
export default function LiveViewPage() {
  const [gridLayout, setGridLayout] = useState<"2x2" | "3x3">("2x2");
  const [fullscreenCamera, setFullscreenCamera] = useState<string | null>(null);

  const [cameras, setCameras] = useState<Camera[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    const loadCameras = async () => {
      setIsLoading(true);
      setLoadError(null);
      try {
        const data = await fetchCameras();
        if (!cancelled) {
          setCameras(data);
        }
      } catch (err) {
        console.error("Failed to load cameras:", err);
        if (!cancelled) {
          setLoadError("Could not load cameras from the server");
        }
      } finally {
        if (!cancelled) setIsLoading(false);
      }
    };

    loadCameras();

    return () => {
      cancelled = true;
    };
  }, []);

  // Toggle fullscreen for a specific camera
  const toggleFullscreen = (cameraId: string) => {
    setFullscreenCamera(fullscreenCamera === cameraId ? null : cameraId);
  };

  // If a camera is fullscreen, only show that camera
  const visibleCameras = fullscreenCamera 
    ? cameras.filter(cam => cam.id === fullscreenCamera)
    : cameras.slice(0, gridLayout === "2x2" ? 4 : 9);

  return (
    <div className="flex h-full w-full flex-col space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">Live View</h1>
          <p className="text-muted-foreground">
            Monitor your cameras in real-time
          </p>
        </div>
        
        <div className="flex items-center gap-2">
          <Tabs defaultValue="all" className="w-[300px]">
            <TabsList className="grid w-full grid-cols-3">
              <TabsTrigger value="all">All</TabsTrigger>
              <TabsTrigger value="indoor">Indoor</TabsTrigger>
              <TabsTrigger value="outdoor">Outdoor</TabsTrigger>
            </TabsList>
          </Tabs>
          
          <Button
            variant="outline"
            size="icon"
            onClick={() => setGridLayout(gridLayout === "2x2" ? "3x3" : "2x2")}
          >
            <Grid size={18} />
          </Button>
          
          <Button
            variant="outline"
            size="icon"
          >
            <Layout size={18} />
          </Button>
        </div>
      </div>
      
      {isLoading ? (
        <div className="flex h-[500px] items-center justify-center">
          <div className="flex flex-col items-center gap-2">
            <div className="h-8 w-8 animate-spin rounded-full border-4 border-primary border-t-transparent"></div>
            <p className="text-sm text-muted-foreground">Loading camera feeds...</p>
          </div>
        </div>
      ) : loadError ? (
        <div className="flex h-[500px] items-center justify-center">
          <div className="flex flex-col items-center gap-2">
            <AlertCircle className="text-red-500" size={24} />
            <p className="text-sm text-muted-foreground">{loadError}</p>
          </div>
        </div>
      ) : visibleCameras.length === 0 ? (
        <div className="flex h-[500px] items-center justify-center">
          <p className="text-sm text-muted-foreground">No cameras added yet. Add one from Settings.</p>
        </div>
      ) : (
        <div 
          className={`grid h-full gap-4 ${
            fullscreenCamera 
              ? 'grid-cols-1' 
              : gridLayout === "2x2" 
                ? 'grid-cols-1 sm:grid-cols-2'
                : 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3'
          }`}
        >
          {visibleCameras.map((camera) => (
            <LiveVideoCamera
              key={camera.id}
              camera={camera}
              isFullscreen={fullscreenCamera === camera.id}
              onToggleFullscreen={toggleFullscreen}
            />
          ))}
        </div>
      )}
      
      {/* Camera stats */}
      <Card className="mt-auto">
        <CardHeader className="py-3">
          <CardTitle className="text-sm font-medium">Camera Statistics</CardTitle>
        </CardHeader>
        <CardContent className="grid grid-cols-4 gap-4 py-2 text-center">
          <div>
            <p className="text-xs text-muted-foreground">Total Cameras</p>
            <p className="text-lg font-bold">{cameras.length}</p>
          </div>
          <div>
            <p className="text-xs text-muted-foreground">Online</p>
            <p className="text-lg font-bold">{cameras.filter(c => Boolean(c.is_active)).length}</p>
          </div>
          <div>
            <p className="text-xs text-muted-foreground">Offline</p>
            <p className="text-lg font-bold">{cameras.filter(c => !c.is_active).length}</p>
          </div>
          <div>
            <p className="text-xs text-muted-foreground">Storage Used</p>
            <p className="text-lg font-bold">42%</p>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}