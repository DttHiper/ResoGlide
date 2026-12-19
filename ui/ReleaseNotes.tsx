import type { ReactNode } from "react";

// Only format the release template. Remote HTML and URLs stay inert text.
function inline(text: string) {
	const parts: ReactNode[] = [];
	let start = 0;
	const tokens =
		/\*\*([^*\n]+)\*\*|`([^`\n]+)`|\[([^[\]\n]+)\]\((https:\/\/[^()\s]+)\)/g;
	for (const match of text.matchAll(tokens)) {
		const [token, bold, code, label, url] = match;
		parts.push(text.slice(start, match.index));
		if (bold) parts.push(<b key={match.index}>{bold}</b>);
		else if (code) parts.push(<code key={match.index}>{code}</code>);
		else parts.push(label, ` (${url})`);
		start = match.index + token.length;
	}
	parts.push(text.slice(start));
	return parts;
}

export function ReleaseNotes({ text }: { text: string }) {
	const blocks = text.replace(/\r\n?/g, "\n").matchAll(/[^\n]+(?:\n[^\n]+)*/g);
	return Array.from(blocks, ({ 0: block, index }) => {
		const heading = /^#{1,3} (.+)$/.exec(block);
		if (heading) return <h2 key={index}>{inline(heading[1])}</h2>;
		const code = /^```(?:text)?\n([\s\S]*)\n```$/.exec(block);
		if (code) return <pre key={index}>{code[1]}</pre>;

		const lines = block.split("\n");
		if (lines.every((line) => line.startsWith("- "))) {
			return (
				<ul key={index}>
					{Array.from(block.matchAll(/^- (.*)$/gm), (item) => (
						<li key={item.index}>{inline(item[1])}</li>
					))}
				</ul>
			);
		}
		if (
			lines[1] === "| --- | --- |" &&
			lines.every((line) => /^\|[^|]+\|[^|]+\|$/.test(line))
		) {
			const [, first, second] = lines[0].split("|");
			return (
				<table key={index}>
					<thead>
						<tr>
							<th>{first.trim()}</th>
							<th>{second.trim()}</th>
						</tr>
					</thead>
					<tbody>
						{lines.slice(2).map((row) => {
							const [, left, right] = row.split("|");
							return (
								<tr key={row}>
									<td>{inline(left.trim())}</td>
									<td>{inline(right.trim())}</td>
								</tr>
							);
						})}
					</tbody>
				</table>
			);
		}
		return <p key={index}>{inline(block)}</p>;
	});
}
