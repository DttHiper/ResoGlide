// Native packages build the frontend on the target OS.
export default {
	define: {
		"import.meta.env.LINUX_GPU_SETUP":
			(process.env.TAURI_ENV_PLATFORM ?? process.platform) === "linux",
	},
};
