// sisome window shim — the only Objective-C++ in the project. AppKit window
// with a CAMetalLayer; all rendering stays in the C++ runtime, this file just
// hands drawables across.
#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>

#include <sisome.hpp>

namespace sm {

struct window::Impl {
    NSWindow* win = nil;
    CAMetalLayer* layer = nil;
    float2 mouse{0.5f, 0.5f};
    bool keys[128] = {};
};

window::window(uint width, uint height, const char* title) : impl_(new Impl) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSRect rect = NSMakeRect(0, 0, width, height);
        impl_->win = [[NSWindow alloc]
            initWithContentRect:rect
                      styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                 NSWindowStyleMaskMiniaturizable)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        impl_->win.title = [NSString stringWithUTF8String:title];
        impl_->win.releasedWhenClosed = NO;

        impl_->layer = [CAMetalLayer layer];
        impl_->layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        impl_->layer.drawableSize = CGSizeMake(width, height);
        impl_->layer.framebufferOnly = NO;  // presented via a compute blit
        impl_->win.contentView.wantsLayer = YES;
        impl_->win.contentView.layer = impl_->layer;

        [impl_->win center];
        [impl_->win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp finishLaunching];
    }
}

window::~window() {
    @autoreleasepool {
        [impl_->win close];
        impl_->win = nil;
        impl_->layer = nil;
    }
    delete impl_;
}

bool window::frame() {
    @autoreleasepool {
        NSEvent* event;
        while ((event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                            untilDate:nil
                                               inMode:NSDefaultRunLoopMode
                                              dequeue:YES])) {
            if (event.type == NSEventTypeKeyDown || event.type == NSEventTypeKeyUp) {
                NSString* chars = event.charactersIgnoringModifiers;
                if (chars.length) {
                    unichar c = [chars characterAtIndex:0];
                    if (c < 128) impl_->keys[c] = event.type == NSEventTypeKeyDown;
                }
                continue;  // swallow key events (no responder chain = beeps)
            }
            [NSApp sendEvent:event];
        }
        // Poll the pointer instead of tracking move events — simpler and it
        // works even when the cursor enters from outside the window.
        NSPoint p = [impl_->win mouseLocationOutsideOfEventStream];
        NSRect bounds = impl_->win.contentView.bounds;
        if (bounds.size.width > 0 && bounds.size.height > 0) {
            impl_->mouse.x = float(p.x / bounds.size.width);
            impl_->mouse.y = 1.0f - float(p.y / bounds.size.height);  // top-left origin
        }
        return impl_->win.isVisible;
    }
}

void window::set_title(const char* title) {
    @autoreleasepool {
        impl_->win.title = [NSString stringWithUTF8String:title];
    }
}

float2 window::mouse() const { return impl_->mouse; }

bool window::mouse_down() const {
    return impl_->win.isKeyWindow && (NSEvent.pressedMouseButtons & 1) != 0;
}

bool window::key(char c) const {
    return c >= 0 && impl_->keys[int(c)];
}

void window::present(device& dev, texture2d tex) {
    @autoreleasepool {
        if (!impl_->layer.device)
            impl_->layer.device = (__bridge id<MTLDevice>)dev.metal_device_raw();
        id<CAMetalDrawable> drawable = [impl_->layer nextDrawable];
        if (!drawable) return;
        dev.present_raw(tex.rec_, (__bridge void*)drawable.texture, (__bridge void*)drawable);
    }
}

}  // namespace sm
