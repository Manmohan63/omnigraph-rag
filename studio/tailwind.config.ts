import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        obsidian: {
          950: "#05070e",
          900: "#0a0e1a",
          850: "#0f1629",
          800: "#141d36",
        },
      },
      boxShadow: {
        "neon-indigo": "0 0 24px -4px rgba(99, 102, 241, 0.55)",
        "neon-emerald": "0 0 24px -4px rgba(16, 185, 129, 0.55)",
      },
    },
  },
  plugins: [],
};

export default config;
