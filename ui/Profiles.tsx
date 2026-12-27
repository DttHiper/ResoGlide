import { useState } from "react";
import { Bookmark, Trash2 } from "lucide-react";
import {
	addProfile,
	makeProfile,
	readProfiles,
	type Profile,
	type ProfileKind,
} from "./profileStore";
import type { Settings } from "./queue";
import type { Plan } from "./videoPlan";
import type { Translate } from "./Viewer";

const key = "resoglide.profiles.v1";
function load() {
	try {
		return readProfiles(localStorage.getItem(key));
	} catch {
		return null;
	}
}
export function Profiles({
	kind,
	settings,
	plan,
	apply,
	t,
	canSave,
}: {
	kind: ProfileKind;
	settings: Settings;
	plan?: Plan;
	apply: (p: Profile) => void;
	t: Translate;
	canSave: boolean;
}) {
	const [all, setAll] = useState(load);
	const [name, setName] = useState("");
	const [selected, select] = useState("");
	const [confirm, setConfirm] = useState(false);
	const [note, setNote] = useState("");
	const list = all?.filter((p) => p.kind === kind) ?? [];
	const current = list.find((p) => p.name === selected);
	function persist(next: Profile[], label: string) {
		localStorage.setItem(key, JSON.stringify(next));
		setAll(next);
		select(label);
		setConfirm(false);
		setName("");
	}
	function save() {
		try {
			const profile = makeProfile(name, kind, settings, plan);
			persist(
				addProfile(readProfiles(localStorage.getItem(key)), profile),
				profile.name,
			);
			setNote(t("Profile saved", "Profil kaydedildi"));
		} catch (e) {
			setNote(
				e instanceof Error && e.message === "duplicate"
					? t("Choose a different name.", "Başka bir ad seç.")
					: e instanceof Error && e.message === "limit"
						? t(
								"You can keep up to 50 profiles.",
								"En fazla 50 profil saklayabilirsin.",
							)
						: t("Cannot save these settings.", "Bu ayarlar kaydedilemedi."),
			);
		}
	}
	function remove() {
		try {
			const next = readProfiles(localStorage.getItem(key)).filter(
				(p) => p.name !== selected || p.kind !== kind,
			);
			persist(next, "");
			setNote(t("Profile deleted", "Profil silindi"));
		} catch {
			setNote(t("Cannot delete profile.", "Profil silinemedi."));
		}
	}
	return (
		<details
			className="profile-settings"
			onToggle={(e) => {
				if (!e.currentTarget.open) {
					setNote("");
					setConfirm(false);
				}
			}}
		>
			<summary>
				{t("My profiles", "Profillerim")}
				{list.length > 0 && <span>{list.length}</span>}
			</summary>
			{!all ? (
				<small role="alert">
					{t("Cannot read local profiles.", "Yerel profiller okunamadı.")}
				</small>
			) : (
				<>
					{list.length > 0 && (
						<>
							<label>
								{t("Saved settings", "Kayıtlı ayarlar")}
								<select
									value={selected}
									onChange={(e) => {
										select(e.target.value);
										setNote("");
										setConfirm(false);
									}}
								>
									<option value="">
										{t("Choose a profile", "Profil seç")}
									</option>
									{list.map((p) => (
										<option key={p.name} value={p.name}>
											{p.name}
										</option>
									))}
								</select>
							</label>
							{current && (
								<div className="profile-actions">
									{confirm ? (
										<>
											<button type="button" onClick={() => setConfirm(false)}>
												{t("Cancel", "İptal")}
											</button>
											<button
												type="button"
												className="discard"
												onClick={remove}
											>
												{t("Confirm deletion", "Silmeyi onayla")}
											</button>
										</>
									) : (
										<>
											<button
												type="button"
												onClick={() => {
													setNote("");
													apply(current);
												}}
											>
												{t("Apply", "Uygula")}
											</button>
											<button type="button" onClick={() => setConfirm(true)}>
												<Trash2 />
												{t("Delete", "Sil")}
											</button>
										</>
									)}
								</div>
							)}
						</>
					)}
					<form
						onSubmit={(e) => {
							e.preventDefault();
							if (canSave && name.trim()) save();
						}}
					>
						<label>
							{t("New profile name", "Yeni profil adı")}
							<input
								name="name"
								value={name}
								autoComplete="off"
								maxLength={48}
								onChange={(e) => {
									setName(e.target.value);
									setNote("");
								}}
							/>
						</label>
						<button type="submit" disabled={!canSave || !name.trim()}>
							<Bookmark />
							{t("Save current settings", "Geçerli ayarları kaydet")}
						</button>
					</form>
					<small>
						{kind === "video"
							? t(
									"Saved on this device without the time range, paths or sleep setting.",
									"Bu cihazda saklanır. Zaman aralığı, dosya yolları ve uyku ayarı kaydedilmez.",
								)
							: t(
									"Profiles stay on this device.",
									"Profiller bu cihazda saklanır.",
								)}
					</small>
					<small role="status">{note}</small>
				</>
			)}
		</details>
	);
}
