# MeshX

Image to 3D web app built with Python (FastAPI + PyTorch TripoSR) and Next.js.

## Setup

Place `image_to_3d.ckpt` (TripoSR checkpoint) in the project root.

### Backend
```bash
cd backend
pip install -r requirements.txt
python main.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

Or run `start.bat` on Windows.
