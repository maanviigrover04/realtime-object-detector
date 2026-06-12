/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        background: '#0e1117',
        secondary: '#262730',
        text: '#fafafa',
        primary: '#ff4b4b'
      }
    },
  },
  plugins: [],
}
