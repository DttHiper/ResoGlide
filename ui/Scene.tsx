export function Scene() {
	return (
		<svg
			aria-hidden="true"
			className="art"
			viewBox="0 0 160 88"
			fill="none"
		>
			<defs>
				<clipPath id="rg-frame">
					<rect x="10" y="4" width="140" height="80" rx="10" />
				</clipPath>
				<linearGradient id="rg-sky" x1="0" y1="0" x2="1" y2="1">
					<stop offset="0%" stopColor="#0B192C" />
					<stop offset="55%" stopColor="#123458" />
					<stop offset="100%" stopColor="#0E5A7A" />
				</linearGradient>
				<linearGradient id="rg-glacier" x1="0" y1="0" x2="1" y2="1">
					<stop offset="0%" stopColor="#38BDF8" />
					<stop offset="100%" stopColor="#2DD4BF" />
				</linearGradient>
			</defs>
			<g clipPath="url(#rg-frame)">
				<rect x="10" y="4" width="140" height="80" fill="url(#rg-sky)" />
				{/* Left half: coarse low-res optical preview */}
				<g opacity="0.65">
					<rect x="10" y="48" width="20" height="36" fill="#1E3A5F" />
					<rect x="30" y="42" width="20" height="42" fill="#254C77" />
					<rect x="50" y="36" width="20" height="48" fill="#1A3554" />
					<rect x="70" y="44" width="10" height="40" fill="#152C47" />
					<rect x="26" y="20" width="18" height="10" fill="#38BDF8" opacity="0.32" />
					<rect x="44" y="24" width="16" height="8" fill="#7DD3FC" opacity="0.24" />
				</g>
				{/* Right half: sharp high-resolution landscape & smooth motion lines */}
				<g>
					<circle cx="116" cy="27" r="10" fill="#7DD3FC" opacity="0.9" />
					<path
						d="M80 56 L104 34 L124 50 L138 38 L150 50 L150 84 L80 84 Z"
						fill="#0284C7"
					/>
					<path
						d="M80 66 L102 48 L120 62 L134 52 L150 64 L150 84 L80 84 Z"
						fill="#0C243D"
					/>
					<path
						d="M90 73 H126 M98 78 H140"
						stroke="url(#rg-glacier)"
						strokeWidth="2"
						strokeLinecap="round"
						opacity="0.75"
					/>
				</g>
				{/* Center precision before/after split line */}
				<line x1="80" y1="4" x2="80" y2="84" stroke="#E0F2FE" strokeWidth="1.5" />
				<circle cx="80" cy="44" r="7" fill="#0F172A" stroke="#38BDF8" strokeWidth="1.5" />
				<path
					d="M77.5 41.5 L75 44 L77.5 46.5 M82.5 41.5 L85 44 L82.5 46.5"
					stroke="#E0F2FE"
					strokeWidth="1.3"
					strokeLinecap="round"
					strokeLinejoin="round"
				/>
			</g>
			<rect
				x="10.75"
				y="4.75"
				width="138.5"
				height="78.5"
				rx="9.25"
				stroke="#38BDF8"
				strokeOpacity="0.3"
				strokeWidth="1.5"
			/>
		</svg>
	);
}
