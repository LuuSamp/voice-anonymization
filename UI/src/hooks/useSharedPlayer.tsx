import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

export type PlayingId = string | null;

export type PlayerStemOption = {
  key: string;
  label: string;
  id: string;
  src: string;
};

export type PlayerTrackMeta = {
  title: string;
  stemKey?: string;
  stemLabel?: string;
  badge?: string;
  stems?: PlayerStemOption[];
};

type SharedPlayerApi = {
  playingId: PlayingId;
  src: string;
  meta: PlayerTrackMeta | null;
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  volume: number;
  muted: boolean;
  toggle: (id: string, src: string, meta?: PlayerTrackMeta) => void;
  play: () => void;
  pause: () => void;
  stop: () => void;
  seek: (time: number) => void;
  setVolume: (volume: number) => void;
  setMuted: (muted: boolean) => void;
  playStemKey: (stemKey: string) => void;
};

const SharedPlayerContext = createContext<SharedPlayerApi | null>(null);

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  return target.isContentEditable;
}

export function SharedPlayerProvider({
  children,
  enableShortcuts = false,
}: {
  children: ReactNode;
  enableShortcuts?: boolean;
}) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const currentSrcRef = useRef<string>("");
  const metaRef = useRef<PlayerTrackMeta | null>(null);
  const [playingId, setPlayingId] = useState<PlayingId>(null);
  const [src, setSrc] = useState("");
  const [meta, setMeta] = useState<PlayerTrackMeta | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolumeState] = useState(1);
  const [muted, setMutedState] = useState(false);

  useEffect(() => {
    const audio = new Audio();
    audio.preload = "metadata";
    audioRef.current = audio;

    const onEnded = () => {
      setPlayingId(null);
      setIsPlaying(false);
    };
    const onTimeUpdate = () => setCurrentTime(audio.currentTime || 0);
    const onDurationChange = () => setDuration(Number.isFinite(audio.duration) ? audio.duration : 0);
    const onPlay = () => setIsPlaying(true);
    const onPause = () => setIsPlaying(false);

    audio.addEventListener("ended", onEnded);
    audio.addEventListener("timeupdate", onTimeUpdate);
    audio.addEventListener("durationchange", onDurationChange);
    audio.addEventListener("loadedmetadata", onDurationChange);
    audio.addEventListener("play", onPlay);
    audio.addEventListener("pause", onPause);

    return () => {
      audio.removeEventListener("ended", onEnded);
      audio.removeEventListener("timeupdate", onTimeUpdate);
      audio.removeEventListener("durationchange", onDurationChange);
      audio.removeEventListener("loadedmetadata", onDurationChange);
      audio.removeEventListener("play", onPlay);
      audio.removeEventListener("pause", onPause);
      audio.pause();
      audio.removeAttribute("src");
      audioRef.current = null;
    };
  }, []);

  const stop = useCallback(() => {
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      audio.currentTime = 0;
    }
    setPlayingId(null);
    setIsPlaying(false);
    setCurrentTime(0);
  }, []);

  const pause = useCallback(() => {
    audioRef.current?.pause();
  }, []);

  const play = useCallback(() => {
    const audio = audioRef.current;
    if (!audio || !currentSrcRef.current) return;
    void audio.play().catch(() => {
      setPlayingId(null);
      setIsPlaying(false);
    });
  }, []);

  const seek = useCallback((time: number) => {
    const audio = audioRef.current;
    if (!audio) return;
    const next = Math.max(0, Math.min(time, Number.isFinite(audio.duration) ? audio.duration : time));
    audio.currentTime = next;
    setCurrentTime(next);
  }, []);

  const setVolume = useCallback((next: number) => {
    const clamped = Math.max(0, Math.min(1, next));
    setVolumeState(clamped);
    const audio = audioRef.current;
    if (audio) {
      audio.volume = clamped;
      if (clamped > 0 && audio.muted) {
        audio.muted = false;
        setMutedState(false);
      }
    }
  }, []);

  const setMuted = useCallback((next: boolean) => {
    setMutedState(next);
    const audio = audioRef.current;
    if (audio) audio.muted = next;
  }, []);

  const loadAndPlay = useCallback((id: string, nextSrc: string, nextMeta?: PlayerTrackMeta) => {
    const audio = audioRef.current;
    if (!audio) return;
    const resolvedMeta = nextMeta ?? metaRef.current;
    metaRef.current = resolvedMeta ?? null;
    setMeta(resolvedMeta ?? null);
    setSrc(nextSrc);
    if (currentSrcRef.current !== nextSrc) {
      audio.src = nextSrc;
      currentSrcRef.current = nextSrc;
    }
    setPlayingId(id);
    void audio.play().catch(() => {
      setPlayingId(null);
      setIsPlaying(false);
    });
  }, []);

  const toggle = useCallback(
    (id: string, nextSrc: string, nextMeta?: PlayerTrackMeta) => {
      const audio = audioRef.current;
      if (!audio) return;
      if (playingId === id) {
        if (!audio.paused) {
          audio.pause();
          return;
        }
        void audio.play().catch(() => {
          setPlayingId(null);
          setIsPlaying(false);
        });
        return;
      }
      loadAndPlay(id, nextSrc, nextMeta);
    },
    [loadAndPlay, playingId],
  );

  const playStemKey = useCallback(
    (stemKey: string) => {
      const stems = metaRef.current?.stems;
      if (!stems?.length) return;
      const stem = stems.find((s) => s.key === stemKey);
      if (!stem) return;
      loadAndPlay(stem.id, stem.src, {
        ...(metaRef.current ?? { title: stem.id }),
        stemKey: stem.key,
        stemLabel: stem.label,
        stems,
      });
    },
    [loadAndPlay],
  );

  useEffect(() => {
    if (!enableShortcuts) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (isTypingTarget(event.target)) return;
      if (event.key === " " || event.code === "Space") {
        event.preventDefault();
        const audio = audioRef.current;
        if (!audio || !currentSrcRef.current) return;
        if (audio.paused) {
          void audio.play().catch(() => {
            setPlayingId(null);
            setIsPlaying(false);
          });
        } else {
          audio.pause();
        }
        return;
      }
      if (event.key === "Escape") {
        stop();
        return;
      }
      if (event.key >= "1" && event.key <= "4") {
        const index = Number(event.key) - 1;
        const stems = metaRef.current?.stems;
        if (!stems?.[index]) return;
        event.preventDefault();
        playStemKey(stems[index].key);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [enableShortcuts, playStemKey, stop]);

  const api = useMemo(
    () => ({
      playingId,
      src,
      meta,
      isPlaying,
      currentTime,
      duration,
      volume,
      muted,
      toggle,
      play,
      pause,
      stop,
      seek,
      setVolume,
      setMuted,
      playStemKey,
    }),
    [
      playingId,
      src,
      meta,
      isPlaying,
      currentTime,
      duration,
      volume,
      muted,
      toggle,
      play,
      pause,
      stop,
      seek,
      setVolume,
      setMuted,
      playStemKey,
    ],
  );

  return <SharedPlayerContext.Provider value={api}>{children}</SharedPlayerContext.Provider>;
}

export function useSharedPlayer(): SharedPlayerApi {
  const ctx = useContext(SharedPlayerContext);
  if (!ctx) {
    throw new Error("useSharedPlayer must be used within SharedPlayerProvider");
  }
  return ctx;
}
