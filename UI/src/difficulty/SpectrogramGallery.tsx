import { useMemo } from "react";
import MixCard from "../components/MixCard";
import type { CatalogItem } from "../types";
import type { DifficultySample } from "./types";
import {
  GALLERY_DEFAULT_LIMIT,
  resolveGalleryPool,
  sampleGalleryClips,
} from "./gallerySampling";

type Props = {
  filtered: DifficultySample[];
  selected: DifficultySample[];
  rest: DifficultySample[];
  focused: DifficultySample | null;
  findItem: (sample: DifficultySample) => CatalogItem | null;
  sampleKey: (sample: DifficultySample) => string;
  onFocus: (sample: DifficultySample) => void;
  onClear: () => void;
};

export default function SpectrogramGallery({
  filtered,
  selected,
  rest,
  focused,
  findItem,
  sampleKey,
  onFocus,
  onClear,
}: Props) {
  const hasBrush = selected.length > 0;

  const pool = useMemo(
    () =>
      resolveGalleryPool({
        scope: hasBrush ? "selection" : "all",
        filtered,
        selected,
        rest,
        hasBrush,
      }),
    [filtered, selected, rest, hasBrush],
  );

  const clips = useMemo(() => {
    if (!hasBrush && focused) return [focused];
    if (!hasBrush) return [];
    return sampleGalleryClips({
      pool,
      mode: "spread",
      limit: GALLERY_DEFAULT_LIMIT,
      activeId: focused ? sampleKey(focused) : null,
    });
  }, [hasBrush, focused, pool, sampleKey]);

  const focusedId = focused ? sampleKey(focused) : null;

  return (
    <section className="difficulty-gallery" aria-label="Selected mixes">
      <div className="difficulty-gallery-bar">
        <span>
          {hasBrush
            ? `Selection · ${selected.length}`
            : focused
              ? "Focused"
              : "Gallery"}
        </span>
        {hasBrush || focused ? (
          <button type="button" className="shell-seg" onClick={onClear}>
            Clear
          </button>
        ) : null}
      </div>

      <div className="difficulty-gallery-scroll">
        {!clips.length ? (
          <p className="muted difficulty-gallery-empty">
            Brush points on the map to fill this gallery. The scatter stays visible above.
          </p>
        ) : (
          <div className="mix-grid difficulty-selection-grid">
            {clips.map((sample) => {
              const item = findItem(sample);
              const key = sampleKey(sample);
              const isFocused = focusedId === key;
              if (!item) {
                return (
                  <section
                    key={key}
                    className={`empty difficulty-selection-missing${isFocused ? " focused" : ""}`}
                    onClick={() => onFocus(sample)}
                  >
                    <h2>{sample.id}</h2>
                    <p className="muted">
                      Metrics loaded, but this clip is missing from catalog.json — re-export UI
                      samples.
                    </p>
                  </section>
                );
              }
              return (
                <div
                  key={key}
                  className={`difficulty-selection-item${isFocused ? " focused" : ""}`}
                  onClick={() => onFocus(sample)}
                >
                  <MixCard item={item} />
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
