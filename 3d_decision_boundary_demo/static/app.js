class DecisionBoundaryVisualizer {
    constructor() {
        this.scene = null;
        this.camera = null;
        this.renderer = null;
        this.controls = null;
        this.surfaceMesh = null;
        this.samplePoints = [];
        this.wrongSamplePoints = [];
        this.ws = null;
        this.isConnected = false;
        this.isRunning = false;
        this.currentSpeed = 0.1;
        this.sampleCount = 0;
        this.metrics = {
            accuracy: 0,
            precision: 0,
            recall: 0
        };

        this.init();
        this.connectWebSocket();
        this.setupEventListeners();
        this.animate();
    }

    init() {
        const container = document.getElementById('canvas-container');
        
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x1a1a2e);
        this.scene.fog = new THREE.Fog(0x1a1a2e, 10, 50);

        const width = container.clientWidth;
        const height = container.clientHeight;
        
        this.camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000);
        this.camera.position.set(3, 2, 3);

        this.renderer = new THREE.WebGLRenderer({ antialias: true });
        this.renderer.setSize(width, height);
        this.renderer.setPixelRatio(window.devicePixelRatio);
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        container.appendChild(this.renderer.domElement);

        this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.05;
        this.controls.minDistance = 1;
        this.controls.maxDistance = 10;
        this.controls.maxPolarAngle = Math.PI / 2.1;

        this.setupLighting();
        this.createAxes();
        this.createGrid();
    }

    setupLighting() {
        const ambientLight = new THREE.AmbientLight(0x404040, 0.6);
        this.scene.add(ambientLight);

        const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
        directionalLight.position.set(5, 10, 5);
        directionalLight.castShadow = true;
        directionalLight.shadow.mapSize.width = 2048;
        directionalLight.shadow.mapSize.height = 2048;
        directionalLight.shadow.camera.near = 0.5;
        directionalLight.shadow.camera.far = 50;
        directionalLight.shadow.camera.left = -10;
        directionalLight.shadow.camera.right = 10;
        directionalLight.shadow.camera.top = 10;
        directionalLight.shadow.camera.bottom = -10;
        this.scene.add(directionalLight);

        const pointLight1 = new THREE.PointLight(0x00d4ff, 0.5, 20);
        pointLight1.position.set(-5, 5, -5);
        this.scene.add(pointLight1);

        const pointLight2 = new THREE.PointLight(0xff6b6b, 0.3, 20);
        pointLight2.position.set(5, 5, 5);
        this.scene.add(pointLight2);
    }

    createAxes() {
        const axisMaterial = new THREE.LineBasicMaterial({ 
            color: 0x555555, 
            transparent: true, 
            opacity: 0.5 
        });
        
        const xPoints = [
            new THREE.Vector3(-1, 0, 0),
            new THREE.Vector3(2, 0, 0)
        ];
        const xGeometry = new THREE.BufferGeometry().setFromPoints(xPoints);
        const xAxis = new THREE.Line(xGeometry, new THREE.LineBasicMaterial({ color: 0x00d4ff, opacity: 0.7, transparent: true }));
        this.scene.add(xAxis);

        const yPoints = [
            new THREE.Vector3(0, -1, 0),
            new THREE.Vector3(0, 2, 0)
        ];
        const yGeometry = new THREE.BufferGeometry().setFromPoints(yPoints);
        const yAxis = new THREE.Line(yGeometry, new THREE.LineBasicMaterial({ color: 0x00ff88, opacity: 0.7, transparent: true }));
        this.scene.add(yAxis);

        const zPoints = [
            new THREE.Vector3(0, 0, -1),
            new THREE.Vector3(0, 0, 2)
        ];
        const zGeometry = new THREE.BufferGeometry().setFromPoints(zPoints);
        const zAxis = new THREE.Line(zGeometry, new THREE.LineBasicMaterial({ color: 0xff6b6b, opacity: 0.7, transparent: true }));
        this.scene.add(zAxis);
    }

    createGrid() {
        const gridHelper = new THREE.GridHelper(4, 40, 0x333333, 0x222222);
        gridHelper.position.y = -0.01;
        this.scene.add(gridHelper);
    }

    createDecisionSurface(surfaceData) {
        if (this.surfaceMesh) {
            this.scene.remove(this.surfaceMesh);
            this.surfaceMesh.geometry.dispose();
            this.surfaceMesh.material.dispose();
        }

        if (!surfaceData || surfaceData.x.length === 0) return;

        const gridSize = surfaceData.grid_size || 30;
        const geometry = new THREE.PlaneGeometry(2, 2, gridSize - 1, gridSize - 1);
        
        const positions = geometry.attributes.position.array;
        const colors = [];

        for (let i = 0; i < positions.length; i += 3) {
            const idx = Math.floor(i / 3);
            const z = surfaceData.z[idx] || 0.5;
            positions[i + 1] = z;

            const colorStr = surfaceData.colors[idx] || 'rgb(128, 100, 128)';
            const rgbMatch = colorStr.match(/rgb\((\d+),\s*(\d+),\s*(\d+)\)/);
            if (rgbMatch) {
                colors.push(
                    parseInt(rgbMatch[1]) / 255,
                    parseInt(rgbMatch[2]) / 255,
                    parseInt(rgbMatch[3]) / 255
                );
            } else {
                colors.push(0.5, 0.4, 0.5);
            }
        }

        geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
        geometry.computeVertexNormals();

        const material = new THREE.MeshPhongMaterial({
            vertexColors: true,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.85,
            shininess: 50,
            specular: 0x333333
        });

        const wireframeMaterial = new THREE.MeshBasicMaterial({
            color: 0x444444,
            wireframe: true,
            transparent: true,
            opacity: 0.3
        });

        this.surfaceMesh = new THREE.Group();
        
        const surface = new THREE.Mesh(geometry, material);
        surface.rotation.x = -Math.PI / 2;
        surface.position.x = 0.5;
        surface.position.z = 0.5;
        surface.castShadow = true;
        surface.receiveShadow = true;
        this.surfaceMesh.add(surface);

        const wireframe = new THREE.Mesh(geometry, wireframeMaterial);
        wireframe.rotation.x = -Math.PI / 2;
        wireframe.position.x = 0.5;
        wireframe.position.z = 0.5;
        this.surfaceMesh.add(wireframe);

        this.scene.add(this.surfaceMesh);
    }

    addSamplePoint(sample) {
        const geometry = new THREE.SphereGeometry(0.03, 16, 16);
        
        let color;
        let isWrong = false;
        
        if (sample.is_correct) {
            color = 0x00ff88;
        } else {
            color = 0xff4444;
            isWrong = true;
        }

        const material = new THREE.MeshPhongMaterial({
            color: color,
            emissive: color,
            emissiveIntensity: 0.3,
            shininess: 100
        });

        const point = new THREE.Mesh(geometry, material);
        point.position.set(sample.x, sample.z + 0.02, sample.y);
        point.castShadow = true;
        
        const glowGeometry = new THREE.SphereGeometry(0.05, 16, 16);
        const glowMaterial = new THREE.MeshBasicMaterial({
            color: color,
            transparent: true,
            opacity: 0.3
        });
        const glow = new THREE.Mesh(glowGeometry, glowMaterial);
        point.add(glow);

        this.scene.add(point);
        this.samplePoints.push(point);

        if (isWrong) {
            this.wrongSamplePoints.push({
                mesh: point,
                startTime: Date.now(),
                duration: 3000
            });
        }

        while (this.samplePoints.length > 500) {
            const oldPoint = this.samplePoints.shift();
            this.scene.remove(oldPoint);
            oldPoint.geometry.dispose();
            oldPoint.material.dispose();
        }
    }

    clearSamplePoints() {
        for (const point of this.samplePoints) {
            this.scene.remove(point);
            point.geometry.dispose();
            point.material.dispose();
        }
        this.samplePoints = [];
        this.wrongSamplePoints = [];
    }

    updateWrongSamples() {
        const now = Date.now();
        this.wrongSamplePoints = this.wrongSamplePoints.filter(item => {
            const elapsed = now - item.startTime;
            if (elapsed > item.duration) {
                return false;
            }

            const progress = elapsed / item.duration;
            const pulse = Math.sin(progress * Math.PI * 6) * 0.5 + 0.5;
            const opacity = 1 - progress;
            
            item.mesh.material.emissiveIntensity = 0.3 + pulse * 0.7;
            item.mesh.scale.setScalar(1 + pulse * 0.3);
            
            return true;
        });
    }

    connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;
        
        this.ws = new WebSocket(wsUrl);

        this.ws.onopen = () => {
            this.isConnected = true;
            this.updateConnectionStatus(true);
            console.log('WebSocket connected');
        };

        this.ws.onclose = () => {
            this.isConnected = false;
            this.updateConnectionStatus(false);
            console.log('WebSocket disconnected');
            
            setTimeout(() => {
                if (!this.isConnected) {
                    this.connectWebSocket();
                }
            }, 3000);
        };

        this.ws.onerror = (error) => {
            console.error('WebSocket error:', error);
        };

        this.ws.onmessage = (event) => {
            const message = JSON.parse(event.data);
            this.handleMessage(message);
        };
    }

    handleMessage(message) {
        switch (message.type) {
            case 'initial_state':
                this.createDecisionSurface(message.surface);
                this.updateUIState(message);
                break;

            case 'sample':
                this.addSamplePoint(message.sample);
                this.updateMetrics(message.sample.metrics);
                this.updateSampleCount(message.sample.sample_count);
                break;

            case 'decision_surface':
                this.createDecisionSurface(message.surface);
                break;

            case 'reset_complete':
                this.clearSamplePoints();
                this.createDecisionSurface(message.surface);
                this.updateUIState(message);
                this.setRunning(false);
                break;

            case 'status':
                this.setRunning(message.is_running);
                break;

            case 'speed_updated':
                this.currentSpeed = message.speed;
                break;
        }
    }

    updateUIState(state) {
        this.sampleCount = state.sample_count || 0;
        this.metrics = state.metrics || { accuracy: 0, precision: 0, recall: 0 };
        this.isRunning = state.is_running || false;

        this.updateSampleCount(this.sampleCount);
        this.updateMetrics(this.metrics);
        this.setRunning(this.isRunning);

        if (state.model_name) {
            document.getElementById('current-model').textContent = state.model_name;
        }
    }

    updateMetrics(metrics) {
        this.metrics = metrics;
        document.getElementById('accuracy').textContent = (metrics.accuracy * 100).toFixed(2) + '%';
        document.getElementById('precision').textContent = (metrics.precision * 100).toFixed(2) + '%';
        document.getElementById('recall').textContent = (metrics.recall * 100).toFixed(2) + '%';
    }

    updateSampleCount(count) {
        this.sampleCount = count;
        document.getElementById('sample-count').textContent = count;
    }

    updateConnectionStatus(connected) {
        const statusEl = document.getElementById('connection-status');
        const textEl = document.getElementById('connection-text');
        
        if (connected) {
            statusEl.classList.remove('disconnected');
            statusEl.classList.add('connected');
            textEl.textContent = '已连接';
        } else {
            statusEl.classList.remove('connected');
            statusEl.classList.add('disconnected');
            textEl.textContent = '已断开';
        }
    }

    setRunning(running) {
        this.isRunning = running;
        const startBtn = document.getElementById('start-btn');
        const stopBtn = document.getElementById('stop-btn');
        const statusIndicator = document.getElementById('status-indicator');
        const statusText = statusIndicator.querySelector('span');

        if (running) {
            startBtn.disabled = true;
            stopBtn.disabled = false;
            statusIndicator.classList.remove('stopped');
            statusIndicator.classList.add('running');
            statusText.textContent = '状态: 运行中';
        } else {
            startBtn.disabled = false;
            stopBtn.disabled = true;
            statusIndicator.classList.remove('running');
            statusIndicator.classList.add('stopped');
            statusText.textContent = '状态: 已停止';
        }
    }

    sendMessage(message) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify(message));
        }
    }

    setupEventListeners() {
        const startBtn = document.getElementById('start-btn');
        const stopBtn = document.getElementById('stop-btn');
        const resetBtn = document.getElementById('reset-btn');
        const modelSelect = document.getElementById('model-select');
        const speedSlider = document.getElementById('speed-slider');
        const speedValue = document.getElementById('speed-value');

        startBtn.addEventListener('click', () => {
            this.sendMessage({
                type: 'start',
                speed: this.currentSpeed
            });
        });

        stopBtn.addEventListener('click', () => {
            this.sendMessage({ type: 'stop' });
        });

        resetBtn.addEventListener('click', () => {
            this.sendMessage({
                type: 'reset',
                model: modelSelect.value
            });
        });

        modelSelect.addEventListener('change', () => {
            this.sendMessage({
                type: 'reset',
                model: modelSelect.value
            });
        });

        speedSlider.addEventListener('input', (e) => {
            this.currentSpeed = parseFloat(e.target.value);
            speedValue.textContent = this.currentSpeed.toFixed(2) + 's';
            this.sendMessage({
                type: 'set_speed',
                speed: this.currentSpeed
            });
        });

        window.addEventListener('resize', () => {
            const container = document.getElementById('canvas-container');
            const width = container.clientWidth;
            const height = container.clientHeight;
            
            this.camera.aspect = width / height;
            this.camera.updateProjectionMatrix();
            this.renderer.setSize(width, height);
        });
    }

    animate() {
        requestAnimationFrame(() => this.animate());

        this.updateWrongSamples();
        this.controls.update();
        this.renderer.render(this.scene, this.camera);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    new DecisionBoundaryVisualizer();
});
