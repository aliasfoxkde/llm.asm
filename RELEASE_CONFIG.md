# Release Configuration - Future Build Targets

**Version:** 1.0.0+  
**Status:** Planned  
**Date:** 2026-12-10

## Overview

Future releases will include multiple build targets to support diverse deployment scenarios:

1. **ISO Installer** - Bare metal installation
2. **WASM Build** - Web demo with CSR-first architecture
3. **Windows Build** - Service with hosted management page
4. **Linux Build** - Service with hosted management page

---

## 1. ISO Installer (Bare Metal)

### Purpose
- Direct hardware installation
- UEFI boot support
- No dependencies on host OS
- Complete system image

### Build Target
```makefile
release-iso: build-asm-llm-os
	@echo "Building ISO installer..."
	@mkdir -p release/v$(VERSION)/iso
	@# Create ISO with isolinux/GRUB
	@grub-mkrescue -o release/v$(VERSION)/llm.asm-v$(VERSION)-installer.iso os/
	@# Generate checksums
	@sha256sum release/v$(VERSION)/llm.asm-v$(VERSION)-installer.iso > release/v$(VERSION)/ISO_CHECKSUMS.txt
```

### Contents
- `llm.asm-v1.0.0-installer.iso` - Bootable ISO image
- `ISO_CHECKSUMS.txt` - SHA256 checksums
- `INSTALL_GUIDE.md` - Installation instructions

### Features
- UEFI boot support
- Automatic hardware detection
- Minimal runtime environment
- Direct hardware access
- No OS dependencies

### Use Cases
- Dedicated inference servers
- Embedded systems
- Bare metal deployments
- Testing and validation

---

## 2. WASM Build (Web Demo)

### Purpose
- Browser-based inference demo
- CSR-first (Client-Side Rendering) architecture
- No server dependencies
- WebGPU/WebGL acceleration

### Build Target
```makefile
release-wasm: build-wasm
	@echo "Building WASM demo..."
	@mkdir -p release/v$(VERSION)/wasm
	@# Build WASM binary
	@emcc -O3 -s WASM=1 -s SIDE_MODULE=1 \
		-s EXPORTED_RUNTIME_METHODS=['ccall','cwrap'] \
		-s ALLOW_MEMORY_GROWTH=1 \
		-o release/v$(VERSION)/wasm/llm.asm.wasm \
		src/inference.c
	@# Build web demo
	@cp -r web-demo/* release/v$(VERSION)/wasm/
	@# Generate checksums
	@sha256sum release/v$(VERSION)/wasm/llm.asm.wasm > release/v$(VERSION)/WASM_CHECKSUMS.txt
```

### Contents
- `llm.asm-v1.0.0-wasm.tar.gz` - WASM build archive
- `WASM_CHECKSUMS.txt` - SHA256 checksums
- `WEB_DEMO_GUIDE.md` - Web demo instructions

### Features
- WebGPU acceleration (when available)
- WebGL fallback
- CSR-first architecture
- Client-side rendering
- No server dependencies
- Offline-capable (PWA)

### Architecture
```
┌─────────────────────────────────────────┐
│         Browser (Client)                │
├─────────────────────────────────────────┤
│  React/Vue/Svelte (CSR)                 │
│  ├─ Inference UI                        │
│  ├─ Model selector                      │
│  └─ Results display                     │
├─────────────────────────────────────────┤
│  WASM Runtime                           │
│  ├─ llm.asm.wasm                        │
│  ├─ WebGPU bindings                     │
│  └─ WebGL fallback                      │
├─────────────────────────────────────────┤
│  Hardware Acceleration                  │
│  ├─ WebGPU (preferred)                  │
│  └─ WebGL (fallback)                    │
└─────────────────────────────────────────┘
```

### Use Cases
- Interactive demos
- Model testing
- Educational purposes
- Quick evaluation
- No-install experience

### Browser Support
- Chrome/Edge 89+ (WebGPU)
- Firefox 93+ (WebGL)
- Safari 16+ (WebGL)

---

## 3. Windows Build (Service)

### Purpose
- Windows service installation
- Hosted management page
- System tray integration
- Auto-start capability

### Build Target
```makefile
release-windows: build-windows
	@echo "Building Windows service..."
	@mkdir -p release/v$(VERSION)/windows
	@# Build Windows executable
	@x86_64-w64-mingw32-gcc -O3 -static \
		-o release/v$(VERSION)/windows/llm.asm.exe \
		src/inference.c src/service.c
	@# Build service installer
	@makensis -V4 windows/installer.nsi
	@# Bundle management page
	@cp -r web-management/* release/v$(VERSION)/windows/
	@# Create archive
	@tar -czf release/v$(VERSION)/llm.asm-v$(VERSION)-windows.tar.gz \
		-C release/v$(VERSION)/windows .
	@# Generate checksums
	@sha256sum release/v$(VERSION)/llm.asm-v$(VERSION)-windows.tar.gz > release/v$(VERSION)/WINDOWS_CHECKSUMS.txt
```

### Contents
- `llm.asm-v1.0.0-windows.tar.gz` - Windows build archive
- `WINDOWS_CHECKSUMS.txt` - SHA256 checksums
- `WINDOWS_INSTALL_GUIDE.md` - Installation instructions

### Features
- Windows service installation
- Auto-start on boot
- System tray icon
- Hosted management page (http://localhost:8080)
- Event log integration
- Windows Firewall configuration

### Management Page
```
http://localhost:8080
├─ Dashboard
│  ├─ System status
│  ├─ Resource usage
│  └─ Active connections
├─ Model Management
│  ├─ Load/unload models
│  ├─ Model configuration
│  └─ Quantization settings
├─ Inference
│  ├─ Interactive chat
│  ├─ Batch processing
│  └─ API testing
├─ Settings
│  ├─ Service configuration
│  ├─ Logging settings
│  └─ Network settings
└─ Logs
   ├─ Service logs
   ├─ Inference logs
   └─ Error logs
```

### Service Configuration
```xml
<service>
  <id>llm-asm</id>
  <name>LLM.ASM Inference Service</name>
  <description>High-performance LLM inference service</description>
  <executable>llm.asm.exe</executable>
  <arguments>--service --port 8080</arguments>
  <startmode>Automatic</startmode>
  <resetfailcount>600</resetfailcount>
</service>
```

### Use Cases
- Production servers
- Enterprise deployments
- Always-on inference
- Remote management
- Multi-user access

---

## 4. Linux Build (Service)

### Purpose
- systemd service installation
- Hosted management page
- Container support
- Package distribution

### Build Target
```makefile
release-linux: build-linux
	@echo "Building Linux service..."
	@mkdir -p release/v$(VERSION)/linux
	@# Build Linux executable
	@gcc -O3 -static \
		-o release/v$(VERSION)/linux/llm.asm \
		src/inference.c src/service.c
	@# Build DEB package
	@fpm -s dir -t deb \
		-n llm-asm \
		-v $(VERSION) \
		--description "High-performance LLM inference service" \
		-C release/v$(VERSION)/linux .
	@# Build RPM package
	@fpm -s dir -t rpm \
		-n llm-asm \
		-v $(VERSION) \
		--description "High-performance LLM inference service" \
		-C release/v$(VERSION)/linux .
	@# Bundle management page
	@cp -r web-management/* release/v$(VERSION)/linux/
	@# Create archive
	@tar -czf release/v$(VERSION)/llm.asm-v$(VERSION)-linux.tar.gz \
		-C release/v$(VERSION)/linux .
	@# Generate checksums
	@sha256sum release/v$(VERSION)/llm.asm-v$(VERSION)-linux.tar.gz > release/v$(VERSION)/LINUX_CHECKSUMS.txt
```

### Contents
- `llm.asm-v1.0.0-linux.tar.gz` - Linux build archive
- `llm-asm_1.0.0_amd64.deb` - Debian package
- `llm-asm-1.0.0.x86_64.rpm` - RPM package
- `LINUX_CHECKSUMS.txt` - SHA256 checksums
- `LINUX_INSTALL_GUIDE.md` - Installation instructions

### Features
- systemd service installation
- Auto-start on boot
- Hosted management page (http://localhost:8080)
- Container support (Docker/Podman)
- Package managers (DEB/RPM)
- SELinux/AppArmor support

### Management Page
Same as Windows build:
```
http://localhost:8080
├─ Dashboard
├─ Model Management
├─ Inference
├─ Settings
└─ Logs
```

### Service Configuration
```ini
[Unit]
Description=LLM.ASM Inference Service
After=network.target

[Service]
Type=simple
User=llm-asm
ExecStart=/usr/bin/llm.asm --service --port 8080
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### Container Support
```dockerfile
FROM alpine:latest
RUN apk add --no-cache ca-certificates
COPY llm.asm /usr/bin/llm.asm
COPY web-management /usr/share/llm-asm/web
EXPOSE 8080
CMD ["/usr/bin/llm.asm", "--service", "--port", "8080"]
```

### Use Cases
- Production servers
- Cloud deployments
- Container orchestration
- Enterprise environments
- Automated deployments

---

## Release Structure

### Directory Layout
```
release/v1.0.0/
├── iso/
│   ├── llm.asm-v1.0.0-installer.iso
│   ├── ISO_CHECKSUMS.txt
│   └── INSTALL_GUIDE.md
├── wasm/
│   ├── llm.asm.wasm
│   ├── index.html
│   ├── app.js
│   ├── styles.css
│   ├── WASM_CHECKSUMS.txt
│   └── WEB_DEMO_GUIDE.md
├── windows/
│   ├── llm.asm.exe
│   ├── installer.nsi
│   ├── web-management/
│   ├── WINDOWS_CHECKSUMS.txt
│   └── WINDOWS_INSTALL_GUIDE.md
├── linux/
│   ├── llm.asm
│   ├── llm-asm_1.0.0_amd64.deb
│   ├── llm-asm-1.0.0.x86_64.rpm
│   ├── web-management/
│   ├── LINUX_CHECKSUMS.txt
│   └── LINUX_INSTALL_GUIDE.md
├── RELEASE_METADATA.json
├── CHECKSUMS.txt
└── RELEASE_NOTES.md
```

### GitHub Release Assets
```
llm.asm-v1.0.0-installer.iso
llm.asm-v1.0.0-wasm.tar.gz
llm.asm-v1.0.0-windows.tar.gz
llm.asm-v1.0.0-linux.tar.gz
llm-asm_1.0.0_amd64.deb
llm-asm-1.0.0.x86_64.rpm
RELEASE_METADATA.json
CHECKSUMS.txt
```

---

## Build Dependencies

### ISO Installer
- `grub-mkrescue` (GRUB 2)
- `xorriso`
- `mtools`

### WASM Build
- `emscripten` (Emscripten SDK)
- `node` (for web demo build)
- `npm` (for dependencies)

### Windows Build
- `mingw-w64` (GCC for Windows)
- `nsis` (Nullsoft Scriptable Install System)
- `wixtoolset` (Windows Installer XML)

### Linux Build
- `gcc` (GNU Compiler Collection)
- `fpm` (Efficient package maker)
- `docker` (for container builds)

---

## CI/CD Integration

### GitHub Actions Workflow
```yaml
name: Release Build

on:
  push:
    tags:
      - 'v*'

jobs:
  build:
    strategy:
      matrix:
        target: [iso, wasm, windows, linux]
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Install dependencies
        run: |
          # Install target-specific dependencies
      - name: Build target
        run: make release-${{ matrix.target }}
      - name: Upload artifacts
        uses: actions/upload-artifact@v3
        with:
          name: ${{ matrix.target }}-build
          path: release/

  release:
    needs: build
    runs-on: ubuntu-latest
    steps:
      - name: Download artifacts
        uses: actions/download-artifact@v3
      - name: Create release
        uses: actions/create-release@v1
        with:
          tag_name: ${{ github.ref }}
          release_name: Release ${{ github.ref }}
          draft: false
          prerelease: false
```

---

## Installation Guides

### ISO Installer
1. Download ISO image
2. Burn to CD/DVD or create bootable USB
3. Boot from media
4. Follow installation wizard
5. Configure settings
6. Reboot into installed system

### WASM Build
1. Download WASM archive
2. Extract to web server directory
3. Serve via HTTP/HTTPS
4. Open in browser
5. Start using demo

### Windows Build
1. Download Windows archive
2. Extract to desired location
3. Run installer as administrator
4. Configure service settings
5. Start service
6. Access management page at http://localhost:8080

### Linux Build
1. Download Linux archive or package
2. Install package:
   - DEB: `sudo dpkg -i llm-asm_1.0.0_amd64.deb`
   - RPM: `sudo rpm -i llm-asm-1.0.0.x86_64.rpm`
   - Or extract and run manually
3. Enable service: `sudo systemctl enable llm-asm`
4. Start service: `sudo systemctl start llm-asm`
5. Access management page at http://localhost:8080

---

## Management Page Features

### Dashboard
- System status
- Resource usage (CPU, memory, GPU)
- Active connections
- Request statistics
- Performance metrics

### Model Management
- Load/unload models
- Model configuration
- Quantization settings
- Expert residency
- Memory management

### Inference
- Interactive chat interface
- Batch processing
- API testing
- Streaming output
- Token statistics

### Settings
- Service configuration
- Logging settings
- Network settings
- Security settings
- Backup/restore

### Logs
- Service logs
- Inference logs
- Error logs
- Performance logs
- Audit logs

---

## Security Considerations

### ISO Installer
- Secure boot support
- Disk encryption (LUKS/BitLocker)
- Signed bootloader
- Verified installation

### WASM Build
- Content Security Policy
- Cross-origin isolation
- WebGPU permissions
- Local storage encryption

### Windows Build
- Windows Firewall configuration
- Service account isolation
- HTTPS support
- Authentication (optional)

### Linux Build
- SELinux/AppArmor profiles
- Service user isolation
- HTTPS support
- Authentication (optional)

---

## Performance Targets

### ISO Installer
- Boot time: < 30 seconds
- Installation time: < 5 minutes
- Inference latency: Native performance

### WASM Build
- Load time: < 5 seconds
- Inference latency: < 2x native
- Memory usage: < 512MB

### Windows Build
- Service start time: < 10 seconds
- Inference latency: Native performance
- Memory usage: < 1GB

### Linux Build
- Service start time: < 5 seconds
- Inference latency: Native performance
- Memory usage: < 1GB

---

## Testing Requirements

### ISO Installer
- UEFI boot test
- Hardware compatibility test
- Installation test
- Post-installation test

### WASM Build
- Browser compatibility test
- WebGPU test
- WebGL test
- Performance test

### Windows Build
- Service installation test
- Service start/stop test
- Management page test
- Performance test

### Linux Build
- Package installation test
- Service start/stop test
- Management page test
- Container test
- Performance test

---

## Documentation Requirements

### User Documentation
- Installation guide (per target)
- Quick start guide
- User manual
- FAQ
- Troubleshooting guide

### Developer Documentation
- Build guide
- API documentation
- Architecture overview
- Contribution guide
- Development setup

### Operations Documentation
- Deployment guide
- Configuration guide
- Monitoring guide
- Backup/restore guide
- Security guide

---

## Release Checklist

### Pre-Release
- [ ] All tests passing
- [ ] Quality checks passing
- [ ] Documentation updated
- [ ] Version bumped
- [ ] Changelog updated
- [ ] Security audit complete

### Build
- [ ] ISO installer built
- [ ] WASM build built
- [ ] Windows build built
- [ ] Linux build built
- [ ] All checksums generated
- [ ] All artifacts verified

### Release
- [ ] GitHub release created
- [ ] All assets uploaded
- [ ] Release notes published
- [ ] Announcements sent
- [ ] Documentation updated

### Post-Release
- [ ] Monitor for issues
- [ ] Collect feedback
- [ ] Update documentation
- [ ] Plan next release

---

## Future Enhancements

### Additional Targets
- macOS build (DMG)
- Android build (APK)
- iOS build (IPA)
- Raspberry Pi build
- ARM64 build

### Additional Features
- Auto-update mechanism
- Telemetry (opt-in)
- Plugin system
- Extension API
- Custom themes

### Additional Platforms
- Kubernetes operator
- Helm chart
- Terraform modules
- Ansible playbooks
- Cloud formation templates

---

**Status:** Planned for v1.1.0+  
**Priority:** High  
**Owner:** Release Engineering Team
