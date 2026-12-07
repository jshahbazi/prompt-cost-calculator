import { defineConfig } from "cf/config";

export default defineConfig({
	worker: {
		name: "llmpromptcost",
		compatibilityDate: "2026-12-01",
		compatibilityFlags: [
			"python_workers",
		],
		entrypoint: "src/entry.py",
		observability: {
			enabled: true,
		},
		domains: [
			"llmpromptcost.site",
		],
	},
});
