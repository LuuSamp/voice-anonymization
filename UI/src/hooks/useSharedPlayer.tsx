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

type PlayingId = string | null;

type SharedPlayerApi = {
  playingId: PlayingId;
  toggle: (id: string, src: string) => void;
  stop: () => void;
};

const SharedPlayerContext = createContext<SharedPlayerApi | null>(null);

export function SharedPlayerProvider({ children }: { children: ReactNode }) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const currentSrcRef = useRef<string>("");
  const [playingId, setPlayingId] = useState<PlayingId>(null);

  useEffect(() => {
    const audio = new Audio();
    audio.preload = "metadata";
    audioRef.current = audio;
    const onEnded = () => setPlayingId(null);
    audio.addEventListener("ended", onEnded);
    return () => {
      audio.removeEventListener("ended", onEnded);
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
  }, []);

  const toggle = useCallback((id: string, src: string) => {
    const audio = audioRef.current;
    if (!audio) return;
    setPlayingId((prev) => {
      if (prev === id) {
        audio.pause();
        return null;
      }
      if (currentSrcRef.current !== src) {
        audio.src = src;
        currentSrcRef.current = src;
      }
      void audio.play().catch(() => setPlayingId(null));
      return id;
    });
  }, []);

  const api = useMemo(() => ({ playingId, toggle, stop }), [playingId, toggle, stop]);

  return <SharedPlayerContext.Provider value={api}>{children}</SharedPlayerContext.Provider>;
}

export function useSharedPlayer(): SharedPlayerApi {
  const ctx = useContext(SharedPlayerContext);
  if (!ctx) {
    throw new Error("useSharedPlayer must be used within SharedPlayerProvider");
  }
  return ctx;
}
