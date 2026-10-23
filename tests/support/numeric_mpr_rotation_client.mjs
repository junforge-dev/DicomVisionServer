import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'

const root = process.argv[2]
const { createServer } = await import(pathToFileURL(resolve(root, 'node_modules/vite/dist/node/index.js')))
let input = ''
for await (const chunk of process.stdin) input += chunk
const { header, pixels, flip } = JSON.parse(input)
const server = await createServer({ root, configFile: false, logLevel: 'silent',
  resolve: { alias: { '@shared': resolve(root, 'src/shared') } },
  server: { middlewareMode: true, hmr: false } })
try {
  const runtime = await server.ssrLoadModule('/src/renderer/src/rendering/slice/runtime.ts')
  const geometry = await server.ssrLoadModule('/src/renderer/src/rendering/slice/geometry.ts')
  const viewId = header.viewId
  runtime.acceptSlice(header, new Uint8Array(Buffer.from(pixels, 'base64')))
  runtime.resizeSliceViewport(viewId, 400, 400)
  runtime.applyLocalSliceOperation({ viewId, opType: 'transform2d', zoom: 1.4, rotationDegrees: 37, hor_flip: flip })
  runtime.applyLocalSliceOperation({ viewId, opType: 'pan', x: 80, y: 0 })
  const view = runtime.getSliceViewport(viewId)
  const center = geometry.patientToScreen(header.metadata.crosshairPatient.center, header.geometry,
    geometry.displayMatrix(header.geometry, view.display.transform, 400, 400))
  const operations = [['start', 0], ['move', Math.PI / 4], ['end', Math.PI / 2]].map(([actionType, angle]) => {
    const canvasX = center[0] + 50 * Math.cos(angle), canvasY = center[1] + 50 * Math.sin(angle)
    return runtime.prepareSliceOperation({ viewId, opType: 'rotate3d', actionType, interactionId: 'paired',
      canvasX, canvasY, canvasWidth: 400, canvasHeight: 400, x: canvasX / 400, y: canvasY / 400 })
  })
  runtime.clearSliceViewports()
  process.stdout.write(JSON.stringify(operations))
} finally {
  await server.close()
}
