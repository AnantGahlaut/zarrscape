# The zarrscape viewer

Plain JavaScript modules (no build step, no npm dependencies) that stream a zarrscape store's tiles onto 3D
terrain with WebGL2. They ship inside the Python package, and `zarrscape.view()` and `zarrscape.publish()` serve
them next to a store. The engine and the interface are built in work packages 7 and 8 (see TASKS.md).
