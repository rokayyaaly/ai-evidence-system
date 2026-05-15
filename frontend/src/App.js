import UploadDashboard from "./UploadDashboard";

export default function App() {
  return (
    <div style={styles.page}>
      <UploadDashboard />
    </div>
  );
}

const styles = {
  page: {
    minHeight: "100vh",
    background: "radial-gradient(circle at top, #0b1220, #020617)",
    display: "flex",
    justifyContent: "center",
    alignItems: "center",
    fontFamily: "Arial"
  }
};