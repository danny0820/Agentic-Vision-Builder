// Decorative aperture: a rotating tick ring, an orbiting scan arc and the
// brand's iris blades. Purely visual, so it stays hidden from assistive tech.
export default function LensEmblem() {
  return (
    <span className="lens-emblem" aria-hidden>
      <svg viewBox="0 0 120 120" focusable="false">
        <circle className="lens-ticks" cx="60" cy="60" r="55" />
        <circle className="lens-track" cx="60" cy="60" r="45" />
        <circle className="lens-scan" cx="60" cy="60" r="45" />
        <g className="lens-blades">
          <g transform="translate(28.8 28.8) scale(2.6)">
            <circle cx="12" cy="12" r="10" />
            <path d="m14.31 8 5.74 9.94" />
            <path d="M9.69 8h11.48" />
            <path d="m7.38 12 5.74-9.94" />
            <path d="M9.69 16 3.95 6.06" />
            <path d="M14.31 16H2.83" />
            <path d="m16.62 12-5.74 9.94" />
          </g>
        </g>
        <circle className="lens-pupil" cx="60" cy="60" r="4.5" />
      </svg>
    </span>
  );
}
